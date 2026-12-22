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


def run(path, model, *args, language="Spanish", mode="translation", expected_status=0):
    before = path.read_bytes()
    out = path.parent / "out"
    with patch.object(cli, "OpenAILLMClient", return_value=model):
        result = cli.main(
            [
                "--input",
                str(path),
                "--output",
                str(out),
                "--mode",
                mode,
                "--language",
                language,
                "--report",
                str(path.parent / "report.json"),
                *args,
            ]
        )
    assert result == expected_status
    assert path.read_bytes() == before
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
    output = run(path, model, "--max-chunk-tokens", "4", "--no-opinion", "--no-fidelity", expected_status=1)
    assert not output.exists(), model.retries
    assert model.retries


def test_review_must_respect_locked_terms(tmp_path):
    path = make_book(tmp_path, "<p>Mr Fox left.</p><p>See you!</p>")
    glossary = tmp_path / "terms.json"
    glossary.write_text(json.dumps({"Mr Fox": "Mr. Fox"}))
    model = Model([["Mr. Fox left.", "See you."]] * 3, prefer=["Mr Fox left.", "See you."])
    output = run(path, model, "--glossary", str(glossary), mode="correction", language="English")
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
    output = run(path, Model([["To ⟦1:Tokyo⟧."]], prefer=["To ⟦1:Tokyo⟧."]), language="English")
    with zipfile.ZipFile(output) as archive:
        p = ET.fromstring(archive.read("c.xhtml")).find(".//{*}p")
    assert p.findtext(".//{*}rt") == "とうきょう"
    assert p.findtext(".//{*}ruby") == "Tokyo"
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
    marked = ["Chapitre ⟦1:suivant⟧", "Ici."]
    output = run(path, Model([marked], prefer=marked), language="French")
    with zipfile.ZipFile(output) as archive:
        link = ET.fromstring(archive.read("c.xhtml")).find(".//{*}a")
    assert link.get("href") == "#n"
    assert link.text == "suivant"
    assert "".join(link.itertext()).strip(), ET.tostring(link, encoding="unicode")
    assert paragraphs(output) == text


def test_minimum_request_count_is_a_lower_bound(tmp_path):
    from stet.report import estimate_book_run

    path = make_book(tmp_path, "<p>Wait!</p><p>Room 42.</p>")
    estimate = estimate_book_run(EpubParser().parse(str(path)))
    model = Model([paragraphs(path)])
    run(path, model, language="English", mode="correction")
    assert estimate.min_requests <= model.requests


def test_opf_language_without_chapter_language_guides_translation(tmp_path):
    path = make_book(tmp_path, "<p>Nobody knew what would happen next.</p>", declare_language=False)
    target = ["Nadie sabía qué sucedería después."]
    output = run(path, Model([target] * 3, prefer=target))
    assert paragraphs(output) == target


def test_rejected_translation_keeps_source_language(tmp_path):
    path = make_book(tmp_path, "<p>Wait 42 days.</p>")
    output = run(path, Model([["Espera."]] * 3), "--update-language", expected_status=1)
    assert not output.exists()
    with zipfile.ZipFile(path) as archive:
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
    output = run(
        path, model, "--no-opinion", "--no-fidelity", "--intensity", "light", language="English", mode="correction"
    )
    assert len(model.retries) == 2
    assert paragraphs(output) == paragraphs(path)


def test_mode_config_and_precedence(tmp_path, monkeypatch):
    assert load_config().mode == "correction"
    cfg = tmp_path / "settings.json"
    cfg.write_text('{"mode":"translation","profiles":{"edit":{"mode":"correction"}}}')
    assert load_config(config_file=cfg).mode == "translation"
    assert load_config(config_file=cfg, profile="edit").mode == "correction"
    monkeypatch.setenv("STET_MODE", "translation")
    assert load_config(config_file=cfg, profile="edit").mode == "translation"
    assert load_config(mode="correction").mode == "correction"
    with pytest.raises(ValueError, match="mode"):
        load_config(mode="other")


def test_tui_mode_switch_and_save(tmp_path):
    from textual.widgets import Select

    path = make_book(tmp_path, "<p>Wait!</p>")
    state = SessionState.from_config(load_config(), input_path=path, output_dir=tmp_path / "out")

    async def scenario():
        app = StetApp(state)
        async with app.run_test(size=(110, 52)) as pilot:
            execute_command(app, "/mode translation")
            assert state.mode == "translation"
            assert state.snapshot().mode == "translation"
            execute_command(app, "/mode correction")
            await pilot.press("ctrl+o")
            await pilot.pause()
            select = app.screen.query_one("#mode-select", Select)
            assert select.value == "correction"
            select.value = "translation"
            await pilot.click("#save-btn")
            await pilot.pause()
            assert state.mode == load_config().mode == "translation"

    asyncio.run(scenario())


def test_cli_default_correction_even_if_language_differs(tmp_path):
    path = make_book(tmp_path, "<p>Nobody knew what would happen next.</p>")
    model = Model([["Nadie sabía qué sucedería después."]] * 3)
    with patch.object(cli, "OpenAILLMClient", return_value=model) as factory:
        assert (
            cli.main(
                [
                    "--input",
                    str(path),
                    "--output",
                    str(tmp_path / "out"),
                    "--language",
                    "Spanish",
                    "--no-opinion",
                    "--no-fidelity",
                ]
            )
            == 0
        )
    assert factory.call_args.kwargs["mode"] == "correction"
    assert paragraphs(tmp_path / "out" / path.name) == paragraphs(path)


def test_translation_skips_style_reviewer_even_with_opinion_enabled(tmp_path):
    path = make_book(tmp_path, "<p>The train arrived late.</p><p>It was raining.</p>")
    target = ["Le train est arrivé en retard.", "Il pleuvait."]
    model = Model([target] * 3, prefer=paragraphs(path))
    output = run(path, model, "--opinion", language="French")
    assert paragraphs(output) == target
    assert model.requests == 2  # one editor and one fidelity call
    assert not model.retries


def test_translation_retries_copied_prose_before_fidelity(tmp_path):
    source = "The train arrived late."
    path = make_book(tmp_path, f"<p>{source}</p><p>It was raining.</p>")
    first = [source, "Llovía."]
    second = ["El tren llegó con retraso.", "Llovía."]
    model = Model([first, [second[0]]], prefer=[source, "Llovía."])
    output = run(path, model)
    assert paragraphs(output) == second
    assert len(model.retries) == 1
    assert "Spanish" in model.retries[0][1]
    assert "It was raining" not in model.retries[0][0]


def test_translation_retries_untranslated_paragraph_even_without_model_checks(tmp_path):
    path = make_book(
        tmp_path, "<p>The train arrived.</p><p>The passengers stepped onto the platform.</p><p>It was raining.</p>"
    )
    model = Model(
        [
            ["Llegó el tren.", "The passengers stepped onto the platform.", "Llovía."],
            ["The passengers stepped onto the platform."],
            ["The passengers stepped onto the platform."],
        ]
    )
    output = run(path, model, "--no-opinion", "--no-fidelity", expected_status=1)
    assert len(model.retries) == 2
    assert not output.exists()
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["chapters"][0]["status"] == "translation_failed"


def test_translation_keeps_names_numbers_and_target_text(tmp_path):
    path = make_book(tmp_path, "<p>Mira</p><p>Leo Smith</p><p>42</p><p>La casa fue una sorpresa para todos.</p>")
    model = Model([paragraphs(path)])
    output = run(path, model)
    assert paragraphs(output) == paragraphs(path)
    assert not model.retries


def test_translation_retries_unchanged_headings(tmp_path):
    path = make_book(tmp_path, "<p>Next chapter</p><p>First</p><p>Second word</p>")
    target = ["Chapitre suivant", "Premier", "Deuxième mot"]
    model = Model([paragraphs(path), target], prefer=target)
    output = run(path, model, language="French")
    assert paragraphs(output) == target
    assert len(model.retries) == 1


def test_translation_preserves_whole_link_and_bilingual_source(tmp_path):
    path = make_book(tmp_path, '<p>Read the <a href="#n">next chapter</a> before you leave.</p>')
    marked = ["Lisez le ⟦1:chapitre suivant⟧ avant de partir."]
    model = Model([marked], prefer=marked)
    out = run(path, model, "--bilingual", language="French")
    with zipfile.ZipFile(out) as archive:
        root = ET.fromstring(archive.read("c.xhtml"))
        assert root.findtext(".//{*}a") == "chapitre suivant"
    assert paragraphs(out) == ["Lisez le chapitre suivant avant de partir.", "Read the next chapter before you leave."]


@pytest.mark.parametrize("bad", ["Le train arrive.", "⟦2:Le train⟧ arrive.", "⟦1: ⟧Le train arrive."])
def test_translation_rejects_lost_or_empty_markers(tmp_path, bad):
    path = make_book(tmp_path, '<p><a href="#n">The train</a> arrives.</p>')
    model = Model([[bad]] * 3)
    output = run(path, model, "--no-opinion", "--no-fidelity", language="French", expected_status=1)
    assert len(model.retries) == 2
    assert "⟦1:The train⟧ arrives." in model.retries[0][0]
    assert not output.exists()


def test_correction_refuses_script_switch(tmp_path):
    path = make_book(tmp_path, "<p>The last train was already gone.</p>")
    model = Model([["最終列車はもう行ってしまった。"]] * 3)
    output = run(path, model, "--no-opinion", "--no-fidelity", mode="correction", language="Japanese")
    assert paragraphs(output) == paragraphs(path)
    assert len(model.retries) == 2


def test_translation_detects_copied_prose_with_stale_target_metadata(tmp_path):
    path = make_book(tmp_path, "<p>The train arrived late.</p>", "fr")
    model = Model([["The train arrived late."], ["Le train est arrivé en retard."]])
    output = run(path, model, "--no-opinion", "--no-fidelity", language="French")
    assert paragraphs(output) == ["Le train est arrivé en retard."]


def test_translation_preserves_unmarked_numbers_in_link(tmp_path):
    path = make_book(tmp_path, '<p><a href="#n">Room 1</a> is open.</p>')
    model = Model([["⟦1:La chambre⟧ est ouverte."]] * 3)
    output = run(path, model, "--no-opinion", "--no-fidelity", language="French", expected_status=1)
    assert len(model.retries) == 2
    assert not output.exists()


def test_translation_retries_english_inside_translated_link(tmp_path):
    path = make_book(tmp_path, '<p>Read the <a href="#n">next chapter</a> before you leave.</p>')
    model = Model([["Lis le ⟦1:next chapter⟧ avant de partir."], ["Lis le ⟦1:chapitre suivant⟧ avant de partir."]])
    output = run(path, model, "--no-opinion", "--no-fidelity", language="French")
    assert len(model.retries) == 1
    assert paragraphs(output) == ["Lis le chapitre suivant avant de partir."]


def test_translated_emphasis_does_not_split_word(tmp_path):
    path = make_book(tmp_path, "<p>Second <em>word</em></p>")
    text = ["Deuxième mot"]
    out = run(path, Model([text], prefer=text), language="French")
    with zipfile.ZipFile(out) as archive:
        assert ET.fromstring(archive.read("c.xhtml")).findtext(".//{*}em") == "mot"
    assert paragraphs(out) == text


def test_tui_mode_estimates_marked_input_and_forgets_stale_review(tmp_path):
    from stet.report import estimate_book_run, format_run_estimate

    path = make_book(tmp_path, '<p><a href="#n">Read the next chapter</a> now.</p>')
    state = SessionState.from_config(load_config(mode="translation"), input_path=path)

    async def scenario():
        app = StetApp(state)
        async with app.run_test(size=(110, 52)):
            with patch.object(app, "_write_log") as log:
                execute_command(app, "/estimate")
                expected = estimate_book_run(EpubParser().parse(str(path), protect_inline=True), opinion=False)
                assert format_run_estimate(expected) in log.call_args.args[0]
            app._last_book = EpubParser().parse(str(path))
            execute_command(app, "/language Portuguese")
            assert app._last_book is None
            app._last_book = EpubParser().parse(str(path))
            execute_command(app, "/mode correction")
            assert app._last_book is None

    asyncio.run(scenario())


def test_manual_review_refuses_to_drop_translation_marker():
    from stet.pipeline import ChapterReviewContext
    from stet.tui.review import ParagraphReviewModal

    async def scenario():
        result = []
        app = StetApp(SessionState.from_config(load_config(mode="translation")))
        ctx = ChapterReviewContext(0, "c.xhtml", ("⟦1:Next⟧",), ("Suivant",))
        async with app.run_test(size=(110, 52)) as pilot:
            modal = ParagraphReviewModal(ctx)
            app.push_screen(modal, result.append)
            await pilot.pause()
            modal.action_commit()
            await pilot.pause()
            assert app.screen is modal and result == []
            await pilot.click("#toggle-0")
            modal.action_commit()
            await pilot.pause()
            assert result == [["⟦1:Next⟧"]]

    asyncio.run(scenario())


def test_translation_retries_copied_navigation_word(tmp_path):
    path = make_book(tmp_path, '<p><a href="#n">Next</a> chapter</p>')
    model = Model([["⟦1:Next⟧ chapitre"], ["Chapitre ⟦1:suivant⟧"]])
    output = run(path, model, "--no-opinion", "--no-fidelity", language="French")
    assert len(model.retries) == 1
    assert paragraphs(output) == ["Chapitre suivant"]


def test_translation_avoids_moving_text_across_break_inside_link(tmp_path):
    path = make_book(tmp_path, '<p><a href="#n">Next<br/>chapter</a> here</p>')
    assert EpubParser().parse(str(path), protect_inline=True).chapters[0].paragraphs == ["Next", "chapter here"]
    model = Model([["Voir le", "chapitre ici"]] * 3)
    out = run(path, model, "--no-opinion", "--no-fidelity", language="French")
    assert paragraphs(out) == ["Voir le", "chapitre ici"]


def test_mode_switch_never_reuses_previous_mode_checkpoint(tmp_path):
    from stet.checkpoint import checkpoint_path

    path = make_book(tmp_path, "<p>The train were late.</p>")
    out = tmp_path / "out" / path.name
    out.parent.mkdir()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("other.xhtml", "<p>Other book</p>")
    args = ["--input", str(path), "--output", str(out.parent), "--language", "French", "--no-fidelity", "--no-opinion"]
    correction = Model([["The train was late."]])
    with patch.object(cli, "OpenAILLMClient", return_value=correction):
        assert cli.main([*args, "--mode", "correction", "--no-copy"]) == 1
    assert correction.requests == 1
    assert checkpoint_path(out).is_file()
    translation = Model([["Le train était en retard."]])
    with patch.object(cli, "OpenAILLMClient", return_value=translation):
        assert cli.main([*args, "--mode", "translation"]) == 0
    assert translation.requests == 1
    assert paragraphs(out) == ["Le train était en retard."]


@pytest.mark.parametrize("mode", ["correction", "translation"])
def test_cli_collects_names_and_reuses_them_after_restart(tmp_path, mode):
    import httpx
    from openai import OpenAI

    path = make_book(tmp_path, "<p>Mira arrived in London.</p>")
    requests = []
    place = "Londres" if mode == "translation" else "London"

    def respond(request):
        requests.append(json.loads(request.content))
        output = "Mira est arrivée à Londres." if mode == "translation" else "Mira arrived in London."
        content = {
            "paragraphs": [output],
            "names": [
                {"source": "London", "target": place, "kind": "place"},
                {"source": "Mira", "target": "Mira", "kind": "character"},
                {"source": "Invented", "target": "Mira", "kind": "character"},
            ],
        }
        return httpx.Response(
            200,
            json={
                "id": "test",
                "created": 0,
                "model": "editor",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(content)},
                    }
                ],
            },
        )

    def client(**kwargs):
        return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs)

    args = [
        "--input",
        str(path),
        "--output",
        str(tmp_path / "out"),
        "--mode",
        mode,
        "--language",
        "French",
        "--no-opinion",
        "--no-fidelity",
    ]
    with patch("stet.llm.OpenAI", client):
        assert cli.main(args) == 0
        assert cli.main(args) == 0
    assert len(requests) == 2
    assert "names" in requests[0]["response_format"]["json_schema"]["schema"]["properties"]
    assert next(iter(requests[0]["response_format"]["json_schema"]["schema"]["properties"])) == "names"
    assert "characters and places" in requests[0]["messages"][1]["content"]
    system = requests[1]["messages"][0]["content"]
    assert f"London -> {place}" in system
    assert "Mira -> Mira" in system
    assert "Invented" not in system


@pytest.mark.parametrize("manual", [False, True])
def test_tui_learns_only_on_acceptance_and_manages_entries(tmp_path, manual):
    from stet.glossary import LearnedGlossary
    from stet.models import NamedChapter

    path = make_book(tmp_path, "<p>Mira walk to London.</p>")
    state = SessionState.from_config(load_config(), input_path=path, output_dir=tmp_path / "out")
    state.manual_review = manual
    state.opinion = state.fidelity = False

    class Editor(Model):
        def edit_paragraphs(self, paragraphs, previous, feedback):
            return NamedChapter.model_validate(
                {
                    "paragraphs": ["Mira walks to London."],
                    "names": [
                        {"kind": "character", "source": "Mira", "target": "Mira"},
                        {"kind": "place", "source": "London", "target": "London"},
                    ],
                }
            )

    def saved():
        return LearnedGlossary(path, "correction", "English").entries

    async def scenario():
        app = StetApp(state, client_factory=lambda *a, **k: Editor([]))
        async with app.run_test(size=(120, 48)) as pilot:
            execute_command(app, "/run")
            if manual:
                async with asyncio.timeout(5):
                    while not app._pending_batch:
                        await pilot.pause(0.03)
                assert saved() == {}
                execute_command(app, "/commit")
            await app.workers.wait_for_complete()
            assert saved() == {"Mira": "Mira", "London": "London"}
            with patch.object(app, "_write_log") as log:
                execute_command(app, "/glossary")
                assert "Mira -> Mira" in log.call_args.args[0]
                execute_command(app, "/mode translation")
                execute_command(app, "/glossary")
                assert "Mira" not in log.call_args.args[0]
                execute_command(app, "/mode correction")
            execute_command(app, "/glossary rm Mira")
            assert saved() == {"London": "London"}
            execute_command(app, "/glossary clear")
            assert saved() == {}
        assert paragraphs(path) == ["Mira walk to London."]

    asyncio.run(scenario())


def test_console_shows_glossary_during_next_chapter(tmp_path, minimal_epub_path):
    from textual.widgets import Input, RichLog

    from stet.models import DiscoveredName, NamedChapter

    path = tmp_path / "ongoing.epub"
    with zipfile.ZipFile(minimal_epub_path) as source, zipfile.ZipFile(path, "w") as archive:
        for member in source.infolist():
            archive.writestr(member, source.read(member).replace(b"A strange figure", b"Mira from London"))
    state = SessionState.from_config(load_config(), input_path=path, output_dir=tmp_path / "out")
    state.opinion = state.fidelity = False
    state.max_workers = 1
    state.glossary = {"Elias": "Elias"}
    editing_second = threading.Event()
    release = threading.Event()

    class Editor(Model):
        def edit_paragraphs(self, paragraphs, previous, feedback):
            if "Chapter 2" in paragraphs[0]:
                editing_second.set()
                assert release.wait(timeout=10)
                return paragraphs
            return NamedChapter(
                paragraphs=paragraphs,
                names=[
                    DiscoveredName(kind="character", source="Mira", target="Mira"),
                    DiscoveredName(kind="place", source="London", target="London"),
                ],
            )

    async def scenario():
        app = StetApp(state, client_factory=lambda *a, **k: Editor([]))
        async with app.run_test(size=(140, 48)) as pilot:
            execute_command(app, "/run")
            try:
                async with asyncio.timeout(5):
                    while not editing_second.is_set():
                        await pilot.pause(0.03)
                log = app.query_one("#log", RichLog)
                cmd = app.query_one("#command-input", Input)
                for command in ("/glossary", "glossary"):
                    log.clear()
                    cmd.focus()
                    cmd.value = command
                    await pilot.press("enter")
                    await pilot.pause()
                    text = "\n".join(line.text for line in log.lines)
                    assert "Mira -> Mira" in text and "London -> London" in text
                    assert "Elias -> Elias" in text
                    assert "Learned (2)" in text and "Manual (1)" in text
                    assert app._pipeline_running
            finally:
                release.set()
                await app.workers.wait_for_complete()

    asyncio.run(scenario())


def test_glossary_without_saved_entries_shows_unconfirmed_names_locally(tmp_path):
    from textual.widgets import RichLog

    from stet.glossary import LearnedGlossary, glossary_path

    path = make_book(tmp_path, "<p>We met Mira in London.</p><p>We saw Mira near London.</p>")
    state = SessionState.from_config(load_config(), input_path=path, output_dir=tmp_path / "out")

    async def scenario():
        app = StetApp(state)
        async with app.run_test(size=(140, 48)) as pilot:
            app.handle_command("/glossary")
            await pilot.pause()
            text = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            assert "Unconfirmed" in text and "Mira" in text and "London" in text
            assert not glossary_path(path).exists()
            assert not LearnedGlossary(path, "correction", "English").path.exists()

    asyncio.run(scenario())


@pytest.mark.parametrize("accepted", [True, False])
def test_reedit_button_keeps_last_accepted_text_and_refreshes_review(tmp_path, accepted):
    from textual.widgets import DataTable, Static

    path = make_book(tmp_path, "<p>The train arrived late.</p>")
    first = ["Le train est arrivé en retard."]
    second = ["Le train est arrivé tard."] if accepted else [""]
    model = Model([first, second, second, second])
    state = SessionState.from_config(
        load_config(mode="translation", target_language="French"),
        input_path=path,
        output_dir=tmp_path / "out",
        fidelity=False,
    )

    async def scenario():
        app = StetApp(state, client_factory=lambda *a, **k: model)
        async with app.run_test(size=(80, 35)) as pilot:
            app.action_start_run()
            await app.workers.wait_for_complete()
            table = app.query_one("#chapters", DataTable)
            await pilot.click(table, offset=(7, 1), times=2)
            await pilot.pause()
            assert app.screen.query("#reedit-btn")
            assert app.screen.query_one("#commit-btn").region.right <= 80
            await pilot.click("#reedit-btn")
            await pilot.pause()
            await app.workers.wait_for_complete()
            expected = second if accepted else first
            assert model.requests == (2 if accepted else 4)
            assert paragraphs(tmp_path / "out" / path.name) == expected
            if not accepted:
                history = (tmp_path / "out" / "book.epub.stet.log").read_text()
                assert "attempt 3/3 re-edit rejected, output unchanged" in history
                assert "kept_original" not in history
            table.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert str(app.screen.query_one("#edited-0", Static).render()) == expected[0]
            assert model.requests == (2 if accepted else 4)

    asyncio.run(scenario())


def test_decision_log_records_every_rejection_before_retry_and_survives_restart(tmp_path):
    path = make_book(tmp_path, "<p>Chapter 3</p><p>The private train arrived late.</p>")
    log = tmp_path / "out" / "book.epub.stet.log"
    target = ["Chapitre 3", "Le train privé est arrivé tard."]

    class ObservedModel(Model):
        def correct_with_feedback(self, text, feedback):
            assert log.is_file()
            assert log.read_text().count("rejected") == len(self.retries) + 1
            return super().correct_with_feedback(text, feedback)

    model = ObservedModel(
        [paragraphs(path), target, target],
        checks=[problem("private model payload", [1]), problem("private model payload", [0])],
    )
    output = run(path, model, language="French", expected_status=1)
    assert not output.exists()
    text = log.read_text()
    assert "row 00" in text and "chapter 3" in text and "translation" in text
    assert "attempt 1/3 rejected" in text and "untranslated" in text
    assert "attempt 2/3 rejected" in text and "fidelity" in text and "omission" in text
    assert "attempt 3/3 rejected" in text and "paragraph 0" in text and "paragraph 1" in text
    assert (
        "translation_failed" in text and "kept_original" not in text and "private" not in text and "train" not in text
    )
    run(path, Model([target]), language="French")
    assert log.read_text().startswith(text) and "accepted" in log.read_text()[len(text) :]


def test_translation_glossary_log_and_console_explain_failure_without_prose(tmp_path):
    from textual.widgets import RichLog

    path = make_book(tmp_path, "<p>Mira saw the train arrive.</p>")
    state = SessionState.from_config(
        load_config(mode="translation", target_language="French"),
        input_path=path,
        output_dir=tmp_path / "out",
        fidelity=False,
    )
    state.glossary = {"Mira": "Mirabelle"}
    model = Model([["Marie vit arriver le train."]] * 3)

    async def scenario():
        app = StetApp(state, client_factory=lambda *a, **k: model)
        async with app.run_test(size=(160, 50)) as pilot:
            app.action_start_run()
            await app.workers.wait_for_complete()
            await pilot.pause()
            console = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            assert "attempt 3/3 rejected" in console and "manual glossary" in console
            assert "stet.log" in console
            assert "Untranslated rows" in console and "Translation incomplete" in console
            assert not (tmp_path / "out" / "book.epub").exists()
            from textual.widgets import DataTable

            table = app.query_one("#chapters", DataTable)
            assert table.get_row("0")[2].plain == "translation failed"
            assert all(cell.style == "red" for cell in table.get_row("0"))
            app._populate_chapter_table()
            assert all(cell.style == "red" for cell in table.get_row("0"))
            app.handle_command("/commit")
            assert not (tmp_path / "out" / "book.epub").exists()
            log = (tmp_path / "out" / "book.epub.stet.log").read_text()
            assert log.count("manual glossary") == 3
            assert "paragraph 0" in log and "translation_failed" in log and "kept_original" not in log
            assert all(word not in log + console for word in ("Mira", "Marie", "Mirabelle", "train"))

    asyncio.run(scenario())


def test_translation_repairs_only_glossary_paragraph_and_keeps_good_prose(tmp_path):
    from stet.glossary import LearnedGlossary

    path = make_book(tmp_path, "<p>The train arrived.</p><p>Mira opened the door.</p><p>The train stopped.</p>")
    names = LearnedGlossary(path, "translation", "French")
    names.learn(["Mira."], ["Mira."], {"Mira": "Mira"})
    first = ["Le train est arrivé.", "Elle a ouvert la porte.", "Le train s'est arrêté."]
    model = Model([first, ["Mira a ouvert la porte."]])
    output = run(path, model, language="French")
    assert paragraphs(output) == [first[0], "Mira a ouvert la porte.", first[2]]
    assert len(model.retries) == 1
    text, note = model.retries[0]
    assert text.endswith("Mira opened the door.") and "The train stopped." not in text
    assert "Paragraph 0" in note and "Mira" in note
    log = (output.parent / "book.epub.stet.log").read_text()
    assert "learned glossary" in log and "paragraph 1" in log and "accepted" in log
    assert "Mira" not in log


def test_learned_character_does_not_lock_lowercase_words_in_same_chapter(tmp_path):
    from stet.glossary import LearnedGlossary

    path = make_book(tmp_path, "<p>Rose was waiting outside.</p><p>She found a rose in the garden.</p>")
    names = LearnedGlossary(path, "translation", "Spanish")
    names.learn(["Rose came home."], ["Rose llegó a casa."], {"Rose": "Rose"})
    target = ["Rose esperaba afuera.", "Encontró una rosa en el jardín."]
    model = Model([target] * 3)
    output = run(path, model)
    assert paragraphs(output) == target
    assert not model.retries
    assert names.relevant("She found a rose.") == {}
    assert names.relevant("Rose found a rose.") == {"Rose": "Rose"}


def test_glossary_log_preserved_after_cancel(tmp_path):
    from textual.widgets import RichLog

    path = make_book(tmp_path, "<p>The train arrived.</p>")
    state = SessionState.from_config(
        load_config(mode="translation", target_language="French"),
        input_path=path,
        output_dir=tmp_path / "out",
        fidelity=False,
    )
    waiting, release = threading.Event(), threading.Event()

    class Editor(Model):
        def correct_with_feedback(self, text, feedback):
            waiting.set()
            assert release.wait(5)
            return ["Le train est arrivé."]

    async def scenario():
        app = StetApp(state, client_factory=lambda *a, **k: Editor([["The train arrived."]]))
        async with app.run_test(size=(160, 50)) as pilot:
            app.action_start_run()
            try:
                assert await asyncio.to_thread(waiting.wait, 4)
                await pilot.press("ctrl+x")
            finally:
                release.set()
                await app.workers.wait_for_complete()
            assert "untranslated" in "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            text = (tmp_path / "out" / "book.epub.stet.log").read_text()
            assert "attempt 1/3 rejected" in text and "untranslated" in text
            assert "train" not in text and "accepted" not in text

    asyncio.run(scenario())


def test_translation_repairs_every_bad_paragraph_in_one_pass(tmp_path):
    from stet.glossary import LearnedGlossary

    path = make_book(
        tmp_path,
        "<p>Mira arrived.</p><p>The train stopped.</p><p>Leo left.</p><p>Wait 42 days.</p><p>Mira and Leo met.</p>",
    )
    terms = LearnedGlossary(path, "translation", "French")
    terms.learn(["Mira and Leo"], ["Mira et Leo"], {"Mira": "Mira", "Leo": "Leo"})
    first = ["Elle arriva.", "Le train s’arrêta.", "Il partit.", "Attendez.", "Ils se rencontrèrent."]
    target = ["Mira arriva.", first[1], "Leo partit.", "Attendez 42 jours.", "Mira et Leo se rencontrèrent."]
    model = Model([first, [target[0]], [target[2]], [target[3]], [target[4]]])
    output = run(path, model, language="French")
    assert paragraphs(output) == target
    assert len(model.retries) == 4
    notes = [note for _, note in model.retries]
    assert all("Paragraph 0" in note for note in notes)
    assert "Mira" in notes[0] and "Leo" not in notes[0]
    assert "Leo" in notes[1] and "Mira" not in notes[1]
    assert "42" in notes[2] and "Leo" not in notes[2]
    assert "Mira" in notes[3] and "Leo" in notes[3]
    log = (output.parent / "book.epub.stet.log").read_text()
    assert "attempt 2/3 accepted" in log
    assert all(f"paragraph {i}" in log for i in [0, 2, 3, 4])
    assert "Mira" not in log and "Leo" not in log


def test_failed_translation_stays_pending_and_resumes_only_failed_row(tmp_path, minimal_epub_path):
    from pathlib import Path

    from stet.checkpoint import checkpoint_path

    path = Path(minimal_epub_path)
    before = path.read_bytes()
    target = ["Chapitre 1", "La nuit était sombre.", "Le vent hurlait.", "Une silhouette apparut."]
    second = ["Chapitre 2", "Le matin révéla la vérité.", "Tout avait changé.", "Un trésor caché fut découvert."]
    model = Model([target, [], [], []])
    args = [
        "--input",
        str(path),
        "--output",
        str(tmp_path / "out"),
        "--mode",
        "translation",
        "--language",
        "French",
        "--max-workers",
        "1",
        "--report",
        str(tmp_path / "summary.json"),
    ]
    with patch.object(cli, "OpenAILLMClient", return_value=model):
        assert cli.main(args) == 1
    dest = tmp_path / "out" / path.name
    chapters = EpubParser().parse(str(dest)).chapters
    assert chapters[0].paragraphs == target
    assert len(chapters[1].paragraphs) == 1 and "/retry 1" in chapters[1].paragraphs[0]
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["summary"]["translation_failed"] == 1 and report["summary"]["kept_original"] == 0
    assert report["chapters"][1]["status"] == "translation_failed"
    assert json.loads(checkpoint_path(dest).read_text())["chapters"] == {"0": target}
    retry = Model([second])
    with patch.object(cli, "OpenAILLMClient", return_value=retry):
        assert cli.main(args) == 0
    assert retry.requests == 2
    assert [c.paragraphs for c in EpubParser().parse(str(dest)).chapters] == [target, second]
    assert not checkpoint_path(dest).exists()
    assert path.read_bytes() == before


def test_rejected_translation_never_replaces_existing_output(tmp_path):
    path = make_book(tmp_path, "<p>The train arrived.</p>")
    dest = run(path, Model([["Le train est arrivé."]]), language="French")
    before = dest.read_bytes()
    for extra in ([], ["--no-copy"]):
        with patch.object(cli, "OpenAILLMClient", return_value=Model([paragraphs(path)] * 3)):
            assert (
                cli.main(
                    [
                        "--input",
                        str(path),
                        "--output",
                        str(dest.parent),
                        "--mode",
                        "translation",
                        "--language",
                        "French",
                        *extra,
                    ]
                )
                == 1
            )
        assert dest.read_bytes() == before


def test_translation_output_limit_is_logged_without_repeating_request(tmp_path):
    from stet import llm

    path = make_book(tmp_path, "<p>The train arrived.</p>")

    class TruncatedModel(Model):
        def correct(self, text):
            self.requests += 1
            raise llm.OutputLimitError("correction")

    model = TruncatedModel([])
    output = run(path, model, language="French", expected_status=1)
    assert model.requests == 1 and not output.exists()
    log = (output.parent / "book.epub.stet.log").read_text()
    assert "attempt 1/3 rejected" in log and "output token limit" in log
    assert "translation_failed" in log
