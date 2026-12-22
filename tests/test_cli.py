import json
import logging
import threading
import zipfile
from importlib.metadata import version
from pathlib import Path

import httpx
import pytest
from lxml import etree
from openai import OpenAI

from stet.cli import main

FIXTURE = Path(__file__).parent / "fixtures" / "minimal.epub"


def test_help_and_version(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    assert "--no-fidelity" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    assert capsys.readouterr().out == f"stet {version('stet')}\n"


@pytest.mark.integration
def test_cli_edits_a_range_with_the_real_sdk(monkeypatch, tmp_path, minimal_epub_path, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("MAX_WORKERS", "1")
    requests = []

    def respond(request):
        requests.append(request)
        payload = json.loads(request.content)
        assert payload["model"] == "editor"
        assert payload["response_format"]["type"] == "json_schema"
        return httpx.Response(
            200,
            json={
                "id": "test",
                "model": "editor",
                "created": 0,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "paragraphs": [
                                        "Chapter 2: The Discovery",
                                        "The rising sun revealed the truth.",
                                        "",
                                        "Hidden treasure was uncovered.",
                                    ]
                                }
                            ),
                        },
                    }
                ],
            },
        )

    def client(**kwargs):
        return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs)

    monkeypatch.setattr("stet.llm.OpenAI", client)
    caplog.set_level(logging.DEBUG)
    assert (
        main(
            [
                "--input",
                minimal_epub_path,
                "--output",
                "out",
                "--initial",
                "1",
                "--base-url",
                "https://editor.example/v1",
                "--api-key",
                "private-test-token",
                "--model",
                "editor",
                "--no-opinion",
                "--no-fidelity",
                "--debug",
            ]
        )
        == 0
    )
    assert len(requests) == 1
    assert requests[0].url == "https://editor.example/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer private-test-token"
    assert "private-test-token" not in caplog.text

    with (
        zipfile.ZipFile(minimal_epub_path) as source,
        zipfile.ZipFile("out/minimal.epub") as output,
    ):
        assert output.read("OEBPS/chapter1.xhtml") == source.read("OEBPS/chapter1.xhtml")
        assert output.infolist()[0].filename == "mimetype"
        assert output.infolist()[0].compress_type == zipfile.ZIP_STORED
        chapter = etree.fromstring(output.read("OEBPS/chapter2.xhtml"))
        assert chapter.find(".//{*}head/{*}title").text == "Chapter 2"
        assert chapter.find(".//{*}span").text == "treasure"
        assert "Hidden treasure was uncovered." in "".join(chapter.itertext())
        assert "Nothing would ever be the same again." not in "".join(chapter.itertext())


def test_cli_rejects_missing_input(tmp_path, caplog):
    assert main(["--input", str(tmp_path / "missing.epub")]) == 1
    assert "Input is not an EPUB file or directory" in caplog.text


def test_cli_rejects_missing_glossary_before_processing_or_tui(monkeypatch, tmp_path, minimal_epub_path, caplog):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    class _ExplodingParser:
        def parse(self, *args, **kwargs):
            raise AssertionError("EPUB processing should not start")

    monkeypatch.setattr("stet.cli.EpubParser", _ExplodingParser)
    monkeypatch.setattr("stet.cli._launch_tui", lambda **kwargs: pytest.fail("TUI should not launch"))
    missing = tmp_path / "missing-glossary.json"
    out_dir = tmp_path / "out"

    assert main(["--input", minimal_epub_path, "--output", str(out_dir), "--glossary", str(missing)]) == 1
    assert "Glossary file not found" in caplog.text
    assert not out_dir.exists()

    assert main(["--tui", "--glossary", str(missing)]) == 1
    assert "Glossary file not found" in caplog.text


def test_cli_rejects_a_source_output_alias(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "original.epub"
    source.write_bytes(FIXTURE.read_bytes())
    original = source.read_bytes()

    assert main(["--input", str(source), "--output", str(tmp_path)]) == 1
    assert "Output EPUB must be separate" in caplog.text
    assert source.read_bytes() == original


def test_invalid_range_does_not_replace_output(tmp_path, minimal_epub_path):
    destination = tmp_path / "minimal.epub"
    destination.write_bytes(b"existing output")
    assert main(["--input", minimal_epub_path, "--output", str(tmp_path), "--initial", "99"]) == 1
    assert destination.read_bytes() == b"existing output"


def test_no_copy_requires_existing_output(tmp_path, minimal_epub_path, caplog):
    assert main(["--input", minimal_epub_path, "--output", str(tmp_path / "out"), "--no-copy"]) == 1
    assert "Output EPUB not found" in caplog.text


def test_bare_stet_on_tty_launches_tui(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    called = {}

    def fake_run_tui(**kwargs):
        called.update(kwargs)
        return 0

    monkeypatch.setattr("stet.cli._launch_tui", fake_run_tui)
    assert main([]) == 0
    assert called["config"].target_language == "English"
    assert called["config"].edit_intensity == "balanced"


def test_tui_flag_passes_cli_overrides_to_tui(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    called = {}

    def fake_run_tui(**kwargs):
        called.update(kwargs)
        return 0

    monkeypatch.setattr("stet.cli._launch_tui", fake_run_tui)
    assert main(["--tui", "--language", "Spanish", "--intensity", "deep", "--temperature", "0.5"]) == 0
    assert called["config"].target_language == "Spanish"
    assert called["config"].edit_intensity == "deep"
    assert called["config"].editor_temperature == 0.5


def test_no_tui_flag_bypasses_tui_on_tty(monkeypatch, tmp_path, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    called = False

    def fake_run_tui(**kwargs):
        nonlocal called
        called = True
        return 0

    monkeypatch.setattr("stet.cli._launch_tui", fake_run_tui)
    assert main(["--no-tui"]) == 1
    assert not called
    assert "Input is not an EPUB file or directory" in caplog.text


def test_style_guide_cli_flag_passes_text_to_tui(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    guide = tmp_path / "style.md"
    guide.write_text("Use British English.", encoding="utf-8")
    called = {}

    def fake_run_tui(**kwargs):
        called.update(kwargs)
        return 0

    monkeypatch.setattr("stet.cli._launch_tui", fake_run_tui)
    assert main(["--tui", "--style-guide", str(guide)]) == 0
    assert called["config"].style_guide == "Use British English."


def test_dry_run_prints_estimate_without_calling_llm(monkeypatch, tmp_path, minimal_epub_path, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    def fail_if_called(*args, **kwargs):
        raise AssertionError("LLM client should not be constructed during --dry-run")

    monkeypatch.setattr("stet.cli.OpenAILLMClient", fail_if_called)
    assert main(["--input", minimal_epub_path, "--output", str(tmp_path / "out"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Dry-run estimate" in out
    assert not (tmp_path / "out" / "minimal.epub").exists()


def test_report_flag_writes_audit_report(monkeypatch, tmp_path, minimal_epub_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    out_dir = tmp_path / "out"
    report_path = tmp_path / "run-report.json"

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def correct(self, text: str) -> list[str]:
            return [f"{p} (edited)" for p in text.split("\n\n")]

        def usage_snapshot(self):
            from stet.llm import TokenUsage

            return TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150, requests=1)

    monkeypatch.setattr("stet.cli.OpenAILLMClient", _FakeClient)
    code = main(
        [
            "--input",
            minimal_epub_path,
            "--output",
            str(out_dir),
            "--no-opinion",
            "--no-fidelity",
            "--report",
            str(report_path),
        ]
    )
    assert code == 0
    assert report_path.is_file()
    import json

    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["summary"]["accepted"] >= 1
    assert data["usage"]["total_tokens"] == 150


def test_batch_flag_processes_all_epubs_in_directory(monkeypatch, tmp_path, minimal_epub_path):
    import shutil

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    shutil.copy2(minimal_epub_path, books_dir / "vol1.epub")
    shutil.copy2(minimal_epub_path, books_dir / "vol2.epub")
    out_dir = tmp_path / "out"

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def correct(self, text: str) -> list[str]:
            return [f"{p} (edited)" for p in text.split("\n\n")]

        def usage_snapshot(self):
            from stet.llm import TokenUsage

            return TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20, requests=1)

    monkeypatch.setattr("stet.cli.OpenAILLMClient", _FakeClient)
    code = main(
        [
            "--input",
            str(books_dir),
            "--output",
            str(out_dir),
            "--batch",
            "--bilingual",
            "--no-opinion",
            "--no-fidelity",
        ]
    )
    assert code == 0
    assert (out_dir / "vol1.epub").is_file()
    assert (out_dir / "vol2.epub").is_file()


def test_headless_cli_wires_cancel_event_and_sets_it_on_interrupt(monkeypatch, tmp_path, minimal_epub_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    client_events = []
    service_events = []
    pipeline_events = []

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            client_events.append(kwargs.get("cancel_event"))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    class _FakeService:
        def __init__(self, *args, **kwargs):
            service_events.append(kwargs.get("cancel_event"))

    class _FakePipeline:
        @staticmethod
        def chapter_range(book, initial, final):
            return range(0)

        def __init__(self, *args, **kwargs):
            pipeline_events.append(kwargs.get("cancel_event"))

        def run(self, *args, **kwargs):
            raise KeyboardInterrupt

    monkeypatch.setattr("stet.cli.OpenAILLMClient", _FakeClient)
    monkeypatch.setattr("stet.cli.CorrectionService", _FakeService)
    monkeypatch.setattr("stet.cli.ReviewService", _FakeService)
    monkeypatch.setattr("stet.cli.BookCorrectionPipeline", _FakePipeline)

    assert main(["--input", minimal_epub_path, "--output", str(tmp_path / "out")]) == 130

    assert len(client_events) == 3
    event = client_events[0]
    assert isinstance(event, threading.Event)
    assert all(item is event for item in client_events)
    assert pipeline_events == [event]
    assert service_events == [event, event]
    assert event.is_set()


def test_skip_chapter_applies_to_estimate_and_validates_index(minimal_epub_path, capsys):
    args = ["--input", minimal_epub_path, "--dry-run", "--skip-chapter"]
    assert main([*args, "0"]) == 0
    assert "1/1 editable chapter" in capsys.readouterr().out
    assert main([*args, "100"]) == 1


def test_cli_publishes_each_chapter_before_later_failure_and_resumes(tmp_path, minimal_epub_path, monkeypatch):
    import time
    from unittest.mock import MagicMock

    from stet.checkpoint import checkpoint_path

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    source = Path(minimal_epub_path)
    original = source.read_bytes()
    dest = tmp_path / "out" / source.name
    client = MagicMock()
    monkeypatch.setattr("stet.cli.OpenAILLMClient", lambda *args, **kwargs: client)
    editor = client.__enter__.return_value
    calls = []

    def edit(text):
        calls.append(text)
        if len(calls) == 2:
            deadline = time.monotonic() + 3
            while not dest.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            raise RuntimeError("interrupted")
        return [
            s.replace("dark and stormy", "cold and stormy").replace("morning sun", "rising sun")
            for s in text.split("\n\n")
        ]

    editor.correct.side_effect = edit
    args = ["--input", str(source), "--output", str(dest.parent), "--max-workers", "1", "--no-fidelity", "--no-opinion"]
    assert main(args) == 1
    assert dest.is_file()
    with zipfile.ZipFile(dest) as partial:
        assert partial.testzip() is None
        assert b"cold and stormy" in partial.read("OEBPS/chapter1.xhtml")
        assert b"morning sun" in partial.read("OEBPS/chapter2.xhtml")
    assert checkpoint_path(dest).exists()
    assert main(args) == 0
    assert len(calls) == 3 and calls[1] == calls[2]
    with zipfile.ZipFile(dest) as final:
        assert b"cold and stormy" in final.read("OEBPS/chapter1.xhtml")
        assert b"rising sun" in final.read("OEBPS/chapter2.xhtml")
    assert source.read_bytes() == original
    assert not checkpoint_path(dest).exists()
