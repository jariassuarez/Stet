"""Book correction and translation regressions with real archives and simulated model responses."""

import asyncio
import json
import os
import threading
import zipfile
from unittest.mock import patch
from xml.etree import ElementTree as ET

import pytest

from stet import cli
from stet.config import load_config
from stet.epub import EpubParser
from stet.models import FidelityCheck, ReviewVerdict
from stet.tui.app import StetApp
from stet.tui.commands import execute_command
from stet.tui.state import SessionState

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith(("EDITOR_", "REVIEWER_", "FIDELITY_", "STET_", "LLM_")) or key in {
            "MAX_WORKERS",
            "TARGET_LANGUAGE",
            "EDIT_INTENSITY",
            "STYLE_GUIDE",
            "MAX_CHUNK_TOKENS",
        }:
            monkeypatch.delenv(key)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def make_book(tmp_path, body, lang="en", *, declare_language=True):
    declaration = f' xml:lang="{lang}"' if declare_language else ""
    path = tmp_path / "book.epub"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="package.opf"/></rootfiles></container>',
        )
        archive.writestr(
            "package.opf",
            f'<package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:language>{lang}</dc:language></metadata><manifest><item id="c" href="c.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c"/></spine></package>',
        )
        archive.writestr(
            "c.xhtml",
            f'<html xmlns="http://www.w3.org/1999/xhtml"{declaration}><head><title>Sample</title></head><body>{body}</body></html>',
        )
    return path


def paragraphs(path):
    return EpubParser().parse(str(path)).chapters[0].paragraphs


class Model:
    def __init__(self, outputs, prefer=(), checks=()):
        self.outputs = iter(outputs)
        self.prefer = prefer
        self.checks = iter(checks)
        self.retries = []
        self.requests = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def correct(self, text):
        self.requests += 1
        return next(self.outputs)

    def correct_with_feedback(self, text, feedback):
        self.retries.append((text, feedback))
        return self.correct(text)

    def review(self, text_a, text_b):
        self.requests += 1
        assert (text_a in self.prefer) != (text_b in self.prefer)
        return ReviewVerdict(
            text_a_quality="",
            text_b_quality="",
            comparison="",
            reasoning="",
            recommendation="",
            better="TEXT_A" if text_a in self.prefer else "TEXT_B",
        )

    def check_fidelity(self, original, corrected):
        self.requests += 1
        return next(self.checks, FidelityCheck(has_issues=False, issues="", recommendation=""))


def run(path, model, *args, language="Spanish"):
    out = path.parent / "out"
    with patch.object(cli, "OpenAILLMClient", return_value=model):
        result = cli.main(
            [
                "--input",
                str(path),
                "--output",
                str(out),
                "--language",
                language,
                "--report",
                str(path.parent / "report.json"),
                *args,
            ]
        )
    assert result == 0
    return out / path.name


@pytest.mark.parametrize("victim", ["input", "output"])
def test_report_preserves_archives(tmp_path, victim):
    path = make_book(tmp_path, "<p>Hello.</p>")
    report = path if victim == "input" else tmp_path / "out" / path.name
    report.parent.mkdir(exist_ok=True)
    if victim == "output":
        report.write_bytes(path.read_bytes())
    before = path.read_bytes()
    with patch.object(cli, "OpenAILLMClient", return_value=Model([["Hola."]], prefer=["Hola."])):
        status = cli.main(["--input", str(path), "--output", str(tmp_path / "out"), "--report", str(report)])
    assert path.read_bytes() == report.read_bytes() == before
    assert status == 1


def test_chunk_counts_cannot_cancel_out(tmp_path):
    path = make_book(tmp_path, "<p>Open it.</p><p>Go away.</p><p>Come in.</p><p>Stop it.</p>")
    first = [["Ábrelo."], ["Entra.", "Entra.", "Para."]]
    model = Model(first * 3)
    output = run(path, model, "--max-chunk-tokens", "4", "--no-opinion", "--no-fidelity")
    assert paragraphs(output) == paragraphs(path), model.retries
    assert model.retries


def test_review_must_respect_locked_terms(tmp_path):
    path = make_book(tmp_path, "<p>Mr Fox left.</p><p>See you!</p>")
    glossary = tmp_path / "terms.json"
    glossary.write_text(json.dumps({"Mr Fox": "Sr. Zorro"}))
    model = Model([["Se fue el Sr. Zorro.", "¡Hasta luego!"]] * 3, prefer=["Mr Fox left.", "¡Hasta luego!"])
    output = run(path, model, "--glossary", str(glossary))
    actual = paragraphs(output)
    assert actual == paragraphs(path)
    assert len(model.retries) == 2


@pytest.mark.parametrize(
    "source,target,language,lang",
    [
        ("Nobody knew what would happen next.", "Nadie sabía qué sucedería después.", "Spanish", "en"),
        (
            "昨天晚上我在回家的路上遇到了一位多年未见的老朋友。",
            "昨夜、家に帰る途中で何年も会っていなかった旧友に出会った。",
            "Japanese",
            "zh",
        ),
    ],
)
def test_translation_should_not_require_character_overlap(tmp_path, source, target, language, lang):
    path = make_book(tmp_path, f"<p>{source}</p>", lang)
    model = Model([[target]] * 3, prefer=[target])
    output = run(path, model, "--update-language", language=language)
    with zipfile.ZipFile(output) as archive:
        metadata = ET.fromstring(archive.read("package.opf")).findtext(".//{*}language")
    assert paragraphs(output) == [target], (metadata, model.retries)
    assert metadata == {"Japanese": "ja", "Spanish": "es"}[language]


def test_ruby_base_text_survives(tmp_path):
    path = make_book(tmp_path, "<p><ruby>東京<rt>とうきょう</rt></ruby>へ。</p>", "ja")
    output = run(path, Model([["To Tokyo."]], prefer=["To Tokyo."]), language="English")
    with zipfile.ZipFile(output) as archive:
        p = ET.fromstring(archive.read("c.xhtml")).find(".//{*}p")
    assert p.findtext(".//{*}rt") == "とうきょう"
    main_text = "".join(p.itertext()).replace("とうきょう", "")
    assert main_text == "To Tokyo.", ET.tostring(p, encoding="unicode")


def test_bilingual_does_not_break_inline_tail(tmp_path):
    path = make_book(tmp_path, "<p>First</p>Second <em>word</em>")
    text = ["Uno", "Dos palabras"]
    output = run(path, Model([text], prefer=text), "--bilingual")
    assert paragraphs(output) == ["Uno", "First", "Dos palabras", "Second word"]


def problem(note, flags):
    return FidelityCheck(
        has_issues=True, issues=note, recommendation=note, issue_type="omission", flagged_paragraphs=flags
    )


def test_preserve_local_feedback(tmp_path):
    path = make_book(tmp_path, "<p>Stay.</p><p>Run!</p>")
    model = Model(
        [["Quédate."], ["¡Corre!"], ["¡Huye!"]],
        checks=[FidelityCheck(has_issues=False, issues="", recommendation=""), problem("Fix paragraph 0.", [0])],
    )
    run(path, model, "--max-chunk-tokens", "1", "--no-opinion")
    assert "Fix paragraph 0." in model.retries[0][1]
    assert "outside this chunk" not in model.retries[0][1]


def test_retry_every_failing_chunk_even_if_one_has_no_flags(tmp_path):
    path = make_book(tmp_path, "<p>Stay.</p><p>Run!</p>")
    model = Model(
        [["Quédate."], ["¡Corre!"], ["¡Espera!"], ["¡Huye!"]],
        checks=[problem("Restore the name.", [0]), problem("Restore the question.", [])],
    )
    run(path, model, "--max-chunk-tokens", "1", "--no-opinion")
    assert len(model.retries) == 2, model.retries
    assert "question" not in model.retries[0][1] and "name" not in model.retries[1][1]


def test_unrenderable_text_does_not_poison_resume(tmp_path):
    path = make_book(tmp_path, "<p>Hello.</p>")
    bad = Model([["Hola\x00."]] * 3)
    good = Model([["Hola."]])
    args = ["--input", str(path), "--output", str(tmp_path / "out"), "--no-opinion", "--no-fidelity"]
    with patch.object(cli, "OpenAILLMClient", return_value=bad):
        first = cli.main(args)
    with patch.object(cli, "OpenAILLMClient", return_value=good):
        second = cli.main(args)
    assert first == second == 0
    assert len(bad.retries) == 2
    assert good.requests == 1


def test_tui_retry_rejects_all_blank(tmp_path):
    path = make_book(tmp_path, "<p>Wait!</p><p>Room 42.</p>")
    dest = tmp_path / "out" / path.name
    dest.parent.mkdir()
    dest.write_bytes(path.read_bytes())
    state = SessionState.from_config(load_config(), input_path=path, output_dir=dest.parent)
    model = Model([["", ""]] * 3)

    async def scenario():
        app = StetApp(state, client_factory=lambda *a, **k: model)
        async with app.run_test(size=(120, 48)):
            execute_command(app, "/retry 0")
            await app.workers.wait_for_complete()
        assert paragraphs(dest) == paragraphs(path)

    asyncio.run(scenario())


def test_tui_retry_respects_cancellation(tmp_path):
    path = make_book(tmp_path, "<p>Wait!</p>")
    dest = tmp_path / "out" / path.name
    dest.parent.mkdir()
    dest.write_bytes(path.read_bytes())
    state = SessionState.from_config(load_config(), input_path=path, output_dir=dest.parent)
    started, release = threading.Event(), threading.Event()

    class SlowModel(Model):
        def correct(self, text):
            started.set()
            assert release.wait(5)
            return ["¡Espera!"]

    async def scenario():
        app = StetApp(state, client_factory=lambda *a, **k: SlowModel([]))
        async with app.run_test(size=(120, 48)):
            execute_command(app, "/retry 0")
            assert await asyncio.to_thread(started.wait, 3)
            execute_command(app, "/cancel")
            release.set()
            await app.workers.wait_for_complete()
        assert paragraphs(dest) == paragraphs(path)

    asyncio.run(scenario())


def test_tui_manual_report_matches_committed_book(tmp_path):
    path = make_book(tmp_path, "<p>Hello.</p>")
    dest = tmp_path / "out" / path.name
    state = SessionState.from_config(load_config(), input_path=path, output_dir=dest.parent)
    state.manual_review = True
    model = Model([["Hola."]], prefer=["Hola."])

    async def scenario():
        app = StetApp(state, client_factory=lambda *a, **k: model)
        async with app.run_test(size=(120, 48)) as pilot:
            execute_command(app, "/run")
            async with asyncio.timeout(5):
                while not app._pending_batch:
                    await pilot.pause(0.03)
            app.query_one("#chapters").focus()
            await pilot.press("enter")
            await pilot.pause()
            await pilot.click("#toggle-0")
            await pilot.pause()
            await pilot.click("#commit-btn")
            await app.workers.wait_for_complete()
            execute_command(app, f"/report {tmp_path}/summary.json")
        assert paragraphs(dest) == paragraphs(path)
        outcome = json.loads((tmp_path / "summary.json").read_text())["chapters"][0]
        assert outcome["changed_paragraphs"] == 0, outcome
        assert outcome["status"] == "kept_original"

    asyncio.run(scenario())


def test_tui_new_provider_does_not_inherit_other_provider_key(tmp_path):
    path = make_book(tmp_path, "<p>Hello.</p>")
    config = load_config(editor=("https://old.invalid/v1", "synthetic-old-key", "old-model"))
    state = SessionState.from_config(config, input_path=path, output_dir=tmp_path / "out")
    calls = []

    def factory(url, key, *args, **kwargs):
        calls.append((url, key))
        return Model([["Hola."]], prefer=["Hola."])

    async def scenario():
        app = StetApp(state, client_factory=factory)
        async with app.run_test(size=(120, 48)):
            execute_command(app, "/preset groq")
            execute_command(app, "/run")
            await app.workers.wait_for_complete()
        assert not state.editor_api_key
        assert all(key != "synthetic-old-key" for _, key in calls), calls

    asyncio.run(scenario())


def test_translated_link_remains_usable(tmp_path):
    path = make_book(tmp_path, '<p><a href="#n">Next</a> chapter</p><p id="n">Here.</p>')
    text = ["Chapitre suivant", "Ici."]
    output = run(path, Model([text], prefer=text), language="French")
    with zipfile.ZipFile(output) as archive:
        link = ET.fromstring(archive.read("c.xhtml")).find(".//{*}a")
    assert link.get("href") == "#n"
    assert "".join(link.itertext()).strip(), ET.tostring(link, encoding="unicode")
    assert paragraphs(output) == text


def test_minimum_request_count_is_a_lower_bound(tmp_path):
    from stet.report import estimate_book_run

    path = make_book(tmp_path, "<p>Wait!</p><p>Room 42.</p>")
    estimate = estimate_book_run(EpubParser().parse(str(path)))
    model = Model([paragraphs(path)])
    run(path, model, language="English")
    assert estimate.min_requests <= model.requests


def test_opf_language_without_chapter_language_guides_translation(tmp_path):
    path = make_book(tmp_path, "<p>Nobody knew what would happen next.</p>", declare_language=False)
    target = ["Nadie sabía qué sucedería después."]
    output = run(path, Model([target] * 3, prefer=target))
    assert paragraphs(output) == target


def test_rejected_translation_keeps_source_language(tmp_path):
    path = make_book(tmp_path, "<p>Wait 42 days.</p>")
    output = run(path, Model([["Espera."]] * 3), "--update-language")
    with zipfile.ZipFile(output) as archive:
        assert ET.fromstring(archive.read("package.opf")).findtext(".//{*}language") == "en"


def test_report_cannot_overwrite_target_of_source_symlink(tmp_path):
    path = make_book(tmp_path, "<p>Hello.</p>")
    backing = path.rename(tmp_path / "source.zip")
    path.symlink_to(backing)
    before = backing.read_bytes()
    with patch.object(cli, "OpenAILLMClient", return_value=Model([["Hola."]], prefer=["Hola."])):
        status = cli.main(["--input", str(path), "--output", str(tmp_path / "out"), "--report", str(backing)])
    assert backing.read_bytes() == before
    assert status == 1


def test_same_language_light_guard_still_rejects_rewrites(tmp_path):
    path = make_book(tmp_path, "<p>Nobody knew what would happen next.</p>", "en-US")
    model = Model([["Blue moons glittered on distant hills."]] * 3)
    output = run(path, model, "--no-opinion", "--no-fidelity", "--intensity", "light", language="English")
    assert len(model.retries) == 2
    assert paragraphs(output) == paragraphs(path)
