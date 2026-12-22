import asyncio
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from stet.config import config_path, load_config
from stet.models import FidelityCheck, ReviewVerdict


class _FakeLLMClient:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def correct(self, text: str) -> list[str]:
        return [f"Edited: {p}" for p in text.split("\n\n")]

    def review(self, text_a: str, text_b: str) -> ReviewVerdict:
        edited_is_a = text_a.startswith("Edited:")
        return ReviewVerdict(
            text_a_quality="better" if edited_is_a else "ok",
            text_b_quality="ok" if edited_is_a else "better",
            comparison="TEXT A is better." if edited_is_a else "TEXT B is better.",
            better="TEXT_A" if edited_is_a else "TEXT_B",
            reasoning="TEXT A is smoother." if edited_is_a else "TEXT B is smoother.",
            recommendation="",
        )

    def check_fidelity(self, original: str, corrected: str) -> FidelityCheck:
        return FidelityCheck(has_issues=False, issues="", recommendation="")

    def correct_with_feedback(self, text: str, feedback: str) -> list[str]:
        return self.correct(text)


@pytest.fixture(autouse=True)
def isolated_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    for key in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LLM_TEMPERATURE",
        "EDITOR_BASE_URL",
        "EDITOR_API_KEY",
        "EDITOR_MODEL",
        "EDITOR_TEMPERATURE",
        "TARGET_LANGUAGE",
        "EDIT_INTENSITY",
    ):
        monkeypatch.delenv(key, raising=False)


def test_mask_secret():
    from stet.tui.state import mask_secret

    assert mask_secret("") == "(unset)"
    assert mask_secret("short") == "••••"
    assert mask_secret("sk-1234567890abcd") == "sk••••abcd"


def test_tui_slash_commands_update_state_and_persist(tmp_path, minimal_epub_path):
    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(cfg, output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            cmd = app.query_one("#command-input")
            for command in (
                f"/book {minimal_epub_path}",
                "/language Spanish",
                "/intensity deep",
                "/temp 0.6",
                "/workers 2",
                "/save",
            ):
                cmd.value = command
                await pilot.press("enter")
                await pilot.pause()

            assert app.state.book_path == Path(minimal_epub_path)
            assert app.state.chapter_count == 2
            assert app.state.target_language == "Spanish"
            assert app.state.edit_intensity == "deep"
            assert app.state.editor_temperature == 0.6
            assert app.state.max_workers == 2
            assert config_path().is_file()

            reloaded = load_config()
            assert reloaded.target_language == "Spanish"
            assert reloaded.edit_intensity == "deep"
            assert reloaded.editor_temperature == 0.6
            assert reloaded.default_max_workers == 2

    asyncio.run(scenario())


def test_tui_runs_pipeline_and_saves_output_epub(tmp_path, minimal_epub_path):
    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    out_dir = tmp_path / "out"

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(
            cfg,
            input_path=Path(minimal_epub_path),
            output_dir=out_dir,
            opinion=False,
            fidelity=False,
        )
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            cmd = app.query_one("#command-input")
            cmd.value = "/run"
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

        output_epub = out_dir / "minimal.epub"
        assert output_epub.is_file()
        with zipfile.ZipFile(output_epub) as zf:
            text = zf.read("OEBPS/chapter1.xhtml").decode("utf-8")
            assert "Edited:" in text

    asyncio.run(scenario())


def test_tui_modals_open_and_close(tmp_path):
    from stet.tui.app import StetApp
    from stet.tui.modals import BookSelectModal, ModelConfigModal, OptionsModal
    from stet.tui.state import SessionState

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(cfg, output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=MagicMock)
        async with app.run_test(size=(100, 48)) as pilot:
            await pilot.press("ctrl+b")
            await pilot.pause()
            assert isinstance(app.screen, BookSelectModal)
            await pilot.press("escape")
            await pilot.pause()

            await pilot.press("ctrl+k")
            await pilot.pause()
            assert isinstance(app.screen, ModelConfigModal)
            await pilot.press("escape")
            await pilot.pause()

            await pilot.press("ctrl+o")
            await pilot.pause()
            assert isinstance(app.screen, OptionsModal)
            await pilot.press("escape")
            await pilot.pause()

    asyncio.run(scenario())


def test_tui_model_and_options_modals_save_to_config(tmp_path, minimal_epub_path):
    from textual.widgets import Input, Select

    from stet.tui.app import StetApp
    from stet.tui.modals import BookSelectModal, ModelConfigModal, OptionsModal
    from stet.tui.state import SessionState

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(cfg, output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            # Book modal apply
            await pilot.press("ctrl+b")
            await pilot.pause()
            assert isinstance(app.screen, BookSelectModal)
            app.screen.query_one("#book-path-input", Input).value = minimal_epub_path
            app.screen.query_one("#initial-input", Input).value = "0"
            app.screen.query_one("#final-input", Input).value = "1"
            await pilot.click("#apply-btn")
            await pilot.pause()
            assert app.state.book_path == Path(minimal_epub_path)
            assert app.state.final == 1

            # Model modal save
            await pilot.press("ctrl+k")
            await pilot.pause()
            assert isinstance(app.screen, ModelConfigModal)
            app.screen.query_one("#editor-url", Input).value = "https://openrouter.ai/api/v1"
            app.screen.query_one("#editor-key", Input).value = "sk-test-123456"
            app.screen.query_one("#editor-model", Input).value = "gpt-4.1"
            app.screen.query_one("#editor-temp", Input).value = "0.3"
            await pilot.click("#save-btn")
            await pilot.pause()
            assert app.state.editor_model == "gpt-4.1"
            assert app.state.editor_api_key == "sk-test-123456"

            # Options modal save
            await pilot.press("ctrl+o")
            await pilot.pause()
            assert isinstance(app.screen, OptionsModal)
            app.screen.query_one("#language-input", Input).value = "French"
            app.screen.query_one("#intensity-select", Select).value = "light"
            app.screen.query_one("#workers-input", Input).value = "3"
            await pilot.click("#save-btn")
            await pilot.pause()
            assert app.state.target_language == "French"
            assert app.state.edit_intensity == "light"
            assert app.state.max_workers == 3

            reloaded = load_config()
            assert reloaded.editor_base_url == "https://openrouter.ai/api/v1"
            assert reloaded.editor_api_key == "sk-test-123456"
            assert reloaded.editor_model == "gpt-4.1"
            assert reloaded.editor_temperature == 0.3
            assert reloaded.target_language == "French"
            assert reloaded.edit_intensity == "light"
            assert reloaded.default_max_workers == 3

    asyncio.run(scenario())


def test_tui_model_modal_apply_to_all_overwrites_all_roles(tmp_path):
    from textual.widgets import Input, Switch

    from stet.tui.app import StetApp
    from stet.tui.modals import ModelConfigModal
    from stet.tui.state import SessionState

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(cfg, output_dir=tmp_path / "out")
        state.reviewer_inherit = False
        state.reviewer_base_url = "https://reviewer.old/v1"
        state.reviewer_api_key = "old-rev-key"
        state.reviewer_model = "old-rev-model"
        state.reviewer_temperature = 1.1
        state.fidelity_inherit = False
        state.fidelity_base_url = "https://fidelity.old/v1"
        state.fidelity_api_key = "old-fid-key"
        state.fidelity_model = "old-fid-model"
        state.fidelity_temperature = 1.4

        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            await pilot.press("ctrl+k")
            await pilot.pause()
            assert isinstance(app.screen, ModelConfigModal)

            app.screen.query_one("#editor-url", Input).value = "https://shared.example/v1"
            app.screen.query_one("#editor-key", Input).value = "sk-shared-9999"
            app.screen.query_one("#editor-model", Input).value = "gpt-4.1-mini"
            app.screen.query_one("#editor-temp", Input).value = "0.4"

            await pilot.click("#apply-all-btn")
            await pilot.pause()

            assert app.screen.query_one("#reviewer-url", Input).value == "https://shared.example/v1"
            assert app.screen.query_one("#reviewer-key", Input).value == "sk-shared-9999"
            assert app.screen.query_one("#reviewer-model", Input).value == "gpt-4.1-mini"
            assert app.screen.query_one("#reviewer-temp", Input).value == "0.4"
            assert app.screen.query_one("#reviewer-inherit", Switch).value is True

            assert app.screen.query_one("#fidelity-url", Input).value == "https://shared.example/v1"
            assert app.screen.query_one("#fidelity-key", Input).value == "sk-shared-9999"
            assert app.screen.query_one("#fidelity-model", Input).value == "gpt-4.1-mini"
            assert app.screen.query_one("#fidelity-temp", Input).value == "0.4"
            assert app.screen.query_one("#fidelity-inherit", Switch).value is True

            await pilot.click("#save-btn")
            await pilot.pause()

            assert app.state.effective_reviewer() == (
                "https://shared.example/v1",
                "sk-shared-9999",
                "gpt-4.1-mini",
                0.4,
            )
            assert app.state.effective_fidelity() == (
                "https://shared.example/v1",
                "sk-shared-9999",
                "gpt-4.1-mini",
                0.4,
            )

            reloaded = load_config()
            assert (
                reloaded.editor_base_url
                == reloaded.reviewer_base_url
                == reloaded.fidelity_base_url
                == "https://shared.example/v1"
            )
            assert reloaded.editor_api_key == reloaded.reviewer_api_key == reloaded.fidelity_api_key == "sk-shared-9999"
            assert reloaded.editor_model == reloaded.reviewer_model == reloaded.fidelity_model == "gpt-4.1-mini"
            assert reloaded.editor_temperature == reloaded.reviewer_temperature == reloaded.fidelity_temperature == 0.4

    asyncio.run(scenario())


def test_tui_model_modal_fetches_models_and_switches_to_select(tmp_path):
    from textual.widgets import Input, Select

    from stet.tui.app import StetApp
    from stet.tui.modals import ModelConfigModal
    from stet.tui.state import SessionState

    fetched_calls: list[tuple[str, str]] = []

    def fake_fetcher(base_url: str, api_key: str) -> list[str]:
        fetched_calls.append((base_url, api_key))
        return ["gpt-4.1", "gpt-4.1-mini", "o3-mini"]

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(cfg, output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient, model_fetcher=fake_fetcher)
        async with app.run_test(size=(100, 48)) as pilot:
            await pilot.press("ctrl+k")
            await pilot.pause()
            assert isinstance(app.screen, ModelConfigModal)

            model_input = app.screen.query_one("#editor-model", Input)
            model_select = app.screen.query_one("#editor-model-select", Select)
            assert model_input.display is True
            assert model_select.display is False

            app.screen.query_one("#editor-url", Input).value = "https://api.openai.com/v1"
            key_input = app.screen.query_one("#editor-key", Input)
            key_input.value = "sk-live-secret"
            key_input.focus()
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert fetched_calls == [("https://api.openai.com/v1", "sk-live-secret")]
            assert model_input.display is False
            assert model_select.display is True

            model_select.value = "gpt-4.1-mini"
            await pilot.pause()
            await pilot.click("#save-btn")
            await pilot.pause()

            assert app.state.editor_model == "gpt-4.1-mini"
            assert load_config().editor_model == "gpt-4.1-mini"

    asyncio.run(scenario())


def test_tui_model_modal_keeps_manual_input_when_fetch_fails(tmp_path):
    from textual.widgets import Input, Select, Static

    from stet.tui.app import StetApp
    from stet.tui.modals import ModelConfigModal
    from stet.tui.state import SessionState

    def failing_fetcher(base_url: str, api_key: str) -> list[str]:
        raise RuntimeError(f"boom {api_key}")

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(cfg, output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient, model_fetcher=failing_fetcher)
        async with app.run_test(size=(100, 48)) as pilot:
            await pilot.press("ctrl+k")
            await pilot.pause()
            assert isinstance(app.screen, ModelConfigModal)

            app.screen.query_one("#editor-url", Input).value = "https://unreachable.invalid/v1"
            key_input = app.screen.query_one("#editor-key", Input)
            key_input.value = "sk-do-not-leak"
            key_input.focus()
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert app.screen.query_one("#editor-model", Input).display is True
            assert app.screen.query_one("#editor-model-select", Select).display is False
            err_text = str(app.screen.query_one("#model-error", Static).render())
            assert "sk-do-not-leak" not in err_text
            assert "Could not fetch models" in err_text

    asyncio.run(scenario())


def test_tui_slash_test_reports_success_and_missing_model(tmp_path):
    from textual.widgets import RichLog

    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    calls: list[tuple[str, str]] = []

    def fake_fetcher(base_url: str, api_key: str) -> list[str]:
        calls.append((base_url, api_key))
        return ["gpt-4.1", "gpt-4.1-mini"]

    async def scenario() -> None:
        cfg = load_config(editor=("https://api.example/v1", "sk-test-key", "gpt-4.1"))
        state = SessionState.from_config(cfg, output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient, model_fetcher=fake_fetcher)
        async with app.run_test(size=(100, 48)) as pilot:
            cmd = app.query_one("#command-input")
            cmd.value = "/test"
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert calls == [("https://api.example/v1", "sk-test-key")]
            log_text = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            assert "OK" in log_text
            assert "gpt-4.1" in log_text
            assert "sk-test-key" not in log_text

    asyncio.run(scenario())


def test_tui_slash_test_reports_failure_without_leaking_key(tmp_path):
    from textual.widgets import RichLog

    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    def failing_fetcher(base_url: str, api_key: str) -> list[str]:
        raise RuntimeError(f"auth failed for {api_key}")

    async def scenario() -> None:
        cfg = load_config(editor=("https://bad.example/v1", "sk-secret-value", "gpt-4.1"))
        state = SessionState.from_config(cfg, output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient, model_fetcher=failing_fetcher)
        async with app.run_test(size=(100, 48)) as pilot:
            cmd = app.query_one("#command-input")
            cmd.value = "/test"
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            log_text = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            assert "failed" in log_text.lower()
            assert "RuntimeError" in log_text
            assert "sk-secret-value" not in log_text

    asyncio.run(scenario())


def test_tui_glossary_commands_persist_per_book(tmp_path, minimal_epub_path):
    from stet.glossary import glossary_path, load_glossary
    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(cfg, input_path=Path(minimal_epub_path), output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            cmd = app.query_one("#command-input")
            for command in ("/glossary add Kurogane=Kurogane", "/glossary add Aether=Ether", "/glossary"):
                cmd.value = command
                await pilot.press("enter")
                await pilot.pause()

            assert app.state.glossary == {"Kurogane": "Kurogane", "Aether": "Ether"}
            saved = load_glossary(glossary_path(Path(minimal_epub_path)))
            assert saved.entries == {"Kurogane": "Kurogane", "Aether": "Ether"}

            cmd.value = "/glossary rm Aether"
            await pilot.press("enter")
            await pilot.pause()
            assert app.state.glossary == {"Kurogane": "Kurogane"}

    asyncio.run(scenario())


def test_tui_diff_preview_opens_modal_without_writing_epub(tmp_path, minimal_epub_path):
    from stet.tui.app import StetApp
    from stet.tui.modals import DiffPreviewModal
    from stet.tui.state import SessionState

    out_dir = tmp_path / "out"

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(cfg, input_path=Path(minimal_epub_path), output_dir=out_dir)
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            cmd = app.query_one("#command-input")
            cmd.value = "/diff 0"
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert isinstance(app.screen, DiffPreviewModal)
            await pilot.press("escape")
            await pilot.pause()
            assert not (out_dir / "minimal.epub").exists()

    asyncio.run(scenario())


def test_tui_style_command_sets_loads_and_clears_style_guide(tmp_path):
    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    guide_file = tmp_path / "style.txt"
    guide_file.write_text("Use em-dashes without spaces.", encoding="utf-8")

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(cfg)
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            cmd = app.query_one("#command-input")
            cmd.value = "/style Keep Japanese honorifics"
            await pilot.press("enter")
            await pilot.pause()
            assert app.state.style_guide == "Keep Japanese honorifics"
            assert app.state.to_stored_dict()["style_guide"] == "Keep Japanese honorifics"

            cmd.value = f"/style file {guide_file}"
            await pilot.press("enter")
            await pilot.pause()
            assert app.state.style_guide == "Use em-dashes without spaces."

            cmd.value = "/style clear"
            await pilot.press("enter")
            await pilot.pause()
            assert app.state.style_guide == ""

    asyncio.run(scenario())


def test_tui_estimate_command_runs_without_calling_llm(tmp_path, minimal_epub_path):
    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(cfg, input_path=Path(minimal_epub_path), output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            cmd = app.query_one("#command-input")
            cmd.value = "/estimate"
            await pilot.press("enter")
            await pilot.pause()
            assert not (tmp_path / "out" / "minimal.epub").exists()

    asyncio.run(scenario())


def test_tui_preset_and_retry_commands(tmp_path, minimal_epub_path):
    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    out_dir = tmp_path / "out"

    async def scenario() -> None:
        cfg = load_config()
        state = SessionState.from_config(cfg, input_path=Path(minimal_epub_path), output_dir=out_dir)
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            cmd = app.query_one("#command-input")
            cmd.value = "/preset ollama"
            await pilot.press("enter")
            await pilot.pause()
            assert app.state.editor_base_url == "http://localhost:11434/v1"

            cmd.value = '/retry 0 "keep dialogue concise"'
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert (out_dir / "minimal.epub").is_file()

    asyncio.run(scenario())


def test_tui_manual_review_option_and_paragraph_modal_commit_and_cancel(tmp_path, minimal_epub_path):
    from textual.widgets import DataTable

    from stet.epub import EpubParser
    from stet.tui.app import StetApp
    from stet.tui.modals import ParagraphReviewModal
    from stet.tui.state import SessionState

    out_dir = tmp_path / "out"

    async def wait_until(predicate, pilot, timeout: float = 5.0) -> None:
        deadline = asyncio.get_running_loop().time() + timeout
        while not predicate():
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError("Timed out waiting for condition")
            await pilot.pause(0.05)

    async def scenario() -> None:
        cfg = load_config(max_workers=1)
        state = SessionState.from_config(cfg, input_path=Path(minimal_epub_path), output_dir=out_dir)
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(120, 48)) as pilot:
            cmd = app.query_one("#command-input")
            cmd.value = "/review on"
            await pilot.press("enter")
            await pilot.pause()
            assert app.state.manual_review is True
            assert app.state.to_stored_dict()["manual_review"] is True

            # Run in manual review mode with 1 worker: pauses after chapter 0 before editing chapter 1
            cmd.value = "/run"
            await pilot.press("enter")
            await wait_until(lambda: 0 in app._pending_batch, pilot)

            dest = out_dir / "minimal.epub"
            assert not dest.exists()
            assert 0 in app._chapter_reviews
            assert 1 not in app._chapter_reviews  # Did NOT keep editing chapter 1 while waiting!

            # Focus chapters table and open row 0 (same RowSelected event as double-click)
            table = app.query_one("#chapters", DataTable)
            table.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, ParagraphReviewModal)
            verdict_text = app.screen._verdicts_markup()
            assert "TEXT_B (edited)" in verdict_text
            assert "Selected" in verdict_text or "B is better." in verdict_text
            assert "Fidelity:" in verdict_text and "OK" in verdict_text
            assert "not run" not in verdict_text

            # Escape returns to the initial main screen without committing
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, ParagraphReviewModal)
            assert not dest.exists()
            assert 0 in app._pending_batch

            # Open row 0 again, toggle paragraph 0 to keep original, then commit chapter 0
            table.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, ParagraphReviewModal)
            await pilot.click("#toggle-0")
            await pilot.pause()
            await pilot.click("#commit-btn")

            # Committing chapter 0 unblocks chapter 1, which then pauses for review
            await wait_until(lambda: 1 in app._pending_batch, pilot)
            assert dest.is_file()
            edited_book = EpubParser().parse(str(dest))
            orig_book = EpubParser().parse(minimal_epub_path)
            assert edited_book.chapters[0].paragraphs[0] == orig_book.chapters[0].paragraphs[0]
            if len(edited_book.chapters[0].paragraphs) > 1:
                assert edited_book.chapters[0].paragraphs[1] != orig_book.chapters[0].paragraphs[1]

            # Commit remaining paused chapter 1 via /commit and finish cleanly
            cmd.focus()
            cmd.value = "/commit"
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert not app._pipeline_running

    asyncio.run(scenario())


def test_highlight_side_by_side_diff_marks_changes_and_escapes_brackets():
    from stet.tui.modals import highlight_side_by_side_diff

    left, right = highlight_side_by_side_diff("He saw [old] wolf.", "He saw [new] fox.")
    assert "\\[old]" in left
    assert "\\[new]" in right
    assert "red" in left
    assert "green" in right

    wm_left, wm_right = highlight_side_by_side_diff("FreeNovel.com", "")
    assert "FreeNovel.com" in wm_left
    assert "removed watermark" in wm_right


def test_tui_single_chapter_review_command_and_invalid_temp(tmp_path, minimal_epub_path):
    from textual.widgets import RichLog

    from stet.tui.app import StetApp
    from stet.tui.modals import ParagraphReviewModal
    from stet.tui.state import SessionState

    out_dir = tmp_path / "out"

    async def scenario() -> None:
        cfg = load_config(max_workers=1)
        state = SessionState.from_config(cfg, input_path=Path(minimal_epub_path), output_dir=out_dir)
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(120, 48)) as pilot:
            cmd = app.query_one("#command-input")

            # Reject non-finite temperature via canonical parse_temperature
            cmd.value = "/temp nan"
            await pilot.press("enter")
            await pilot.pause()
            assert app.state.editor_temperature is None

            # Single-chapter /review 0 delegates through BookCorrectionPipeline and opens ParagraphReviewModal
            cmd.value = "/review 0"
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            log = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            assert "Chapter 00 edited" in log and "Chapter 00 reviewed" in log
            assert isinstance(app.screen, ParagraphReviewModal)
            verdict_text = app.screen._verdicts_markup()
            assert "TEXT_B (edited)" in verdict_text
            assert "Fidelity:" in verdict_text and "OK" in verdict_text

            await pilot.click("#commit-btn")
            await pilot.pause()
            assert (out_dir / "minimal.epub").is_file()
            assert 0 in app._committed_chapters

            # Out-of-bounds /range must be rejected and not deadlock /run
            cmd.focus()
            cmd.value = "/range 0 99"
            await pilot.press("enter")
            await pilot.pause()
            assert app.state.final == 0

            # Invalid /opinion value must not silently toggle off
            assert app.state.opinion is True
            cmd.value = "/opinion maybe"
            await pilot.press("enter")
            await pilot.pause()
            assert app.state.opinion is True

            # structured_output=False must survive SessionState.from_config and /save
            app.state.structured_output = False
            app.state.save()
            assert load_config().structured_output is False

    asyncio.run(scenario())


def test_tui_guards_state_mutations_while_running_and_escapes_diff_markup(minimal_epub_path, tmp_path):
    from stet.tui.app import StetApp
    from stet.tui.review import DiffPreviewModal
    from stet.tui.state import SessionState

    cfg = load_config()
    state = SessionState.from_config(cfg, input_path=Path(minimal_epub_path), output_dir=tmp_path / "out")

    # SessionState.snapshot() isolates mutable collections
    snap = state.snapshot()
    state.glossary["A"] = "B"
    assert "A" not in snap.glossary

    async def scenario():
        app = StetApp(state)
        async with app.run_test() as pilot:
            # While running, mutating commands must be rejected
            app._pipeline_running = True
            app.handle_command("/language Spanish")
            app.handle_command("/glossary add Hero=Hero")
            app.handle_command("/model other-model")
            await pilot.pause()
            assert app.state.target_language == "English"
            assert "Hero" not in app.state.glossary
            assert app.state.editor_model == cfg.editor_model
            app._pipeline_running = False

            # DiffPreviewModal must escape bracketed Rich markup in prose & guard notes
            app.push_screen(
                DiffPreviewModal(
                    chapter_index=0,
                    chapter_name="[ch0].xhtml",
                    originals=["[System] Hello [/world]."],
                    edited=["[System] Hi [/world]!"],
                    guard_note="Check [bracket] tag",
                )
            )
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()

    asyncio.run(scenario())


def test_tui_book_switch_resets_stale_run_state(tmp_path, minimal_epub_path):
    import threading

    from textual.widgets import Input

    from stet.config import save_profile
    from stet.epub import EpubParser
    from stet.pipeline import ChapterReviewContext
    from stet.report import RunReport
    from stet.tui.app import StetApp
    from stet.tui.modals import BookSelectModal
    from stet.tui.state import SessionState

    first_book = Path(minimal_epub_path)
    second_book = tmp_path / "second.epub"
    second_book.write_bytes(first_book.read_bytes())
    out_dir = tmp_path / "out"

    def seed_stale_run_state(app: StetApp) -> None:
        app._last_book = EpubParser().parse(str(first_book))
        app._chapter_reviews[0] = ChapterReviewContext(
            chapter_index=0,
            source_path="chapter1.xhtml",
            originals=("Original.",),
            edited=("Edited.",),
        )
        app._committed_chapters.add(0)
        app._fresh_commit_pending = True
        app._pending_batch.add(0)
        app._batch_continue_event = threading.Event()
        app._last_report = RunReport(book_name="Stale book", elapsed_seconds=1.0, chapters=())

    def assert_run_state_cleared(app: StetApp) -> None:
        assert app._last_book is None
        assert app._chapter_reviews == {}
        assert app._committed_chapters == set()
        assert not app._fresh_commit_pending
        assert app._pending_batch == set()
        assert app._batch_continue_event is None
        assert app._last_report is None

    async def scenario() -> None:
        state = SessionState.from_config(load_config(), input_path=first_book, output_dir=out_dir)
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            cmd = app.query_one("#command-input")

            seed_stale_run_state(app)
            cmd.value = f"/book {second_book}"
            await pilot.press("enter")
            await pilot.pause()
            assert app.state.book_path == second_book
            assert_run_state_cleared(app)

            # A commit after switching must not touch the previous book or crash.
            cmd.value = "/commit"
            await pilot.press("enter")
            await pilot.pause()
            assert not any(out_dir.glob("*.epub"))

            seed_stale_run_state(app)
            await pilot.press("ctrl+b")
            await pilot.pause()
            assert isinstance(app.screen, BookSelectModal)
            app.screen.query_one("#book-path-input", Input).value = str(first_book)
            await pilot.click("#apply-btn")
            await pilot.pause()
            assert app.state.book_path == first_book
            assert_run_state_cleared(app)

            save_profile("switch-profile", state.to_stored_dict())
            seed_stale_run_state(app)
            cmd.focus()
            cmd.value = "/profile use switch-profile"
            await pilot.press("enter")
            await pilot.pause()
            assert_run_state_cleared(app)

    asyncio.run(scenario())


def test_tui_row_selected_guard_blocks_review_modal_during_active_run(tmp_path, minimal_epub_path):
    import threading

    from textual.widgets import DataTable, RichLog

    from stet.epub import EpubParser
    from stet.pipeline import ChapterReviewContext
    from stet.tui.app import StetApp
    from stet.tui.modals import ParagraphReviewModal
    from stet.tui.state import SessionState

    async def scenario() -> None:
        state = SessionState.from_config(load_config(), input_path=Path(minimal_epub_path), output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(120, 48)) as pilot:
            book = EpubParser().parse(minimal_epub_path)
            ctx = ChapterReviewContext(
                chapter_index=0,
                source_path="chapter1.xhtml",
                originals=("Original.",),
                edited=("Edited.",),
            )
            app._last_book = book
            app._chapter_reviews[0] = ctx
            app._pipeline_running = True
            table = app.query_one("#chapters", DataTable)
            table.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert not isinstance(app.screen, ParagraphReviewModal)
            log_text = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            assert "still in progress" in log_text

            # Second line of defense: a direct call must also be blocked while running.
            app._open_single_chapter_review_modal(book, 0, ctx)
            await pilot.pause()
            assert not isinstance(app.screen, ParagraphReviewModal)

            # A chapter paused for manual review may still open its stored context.
            app._pending_batch.add(0)
            app._batch_continue_event = threading.Event()
            table.focus()
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, ParagraphReviewModal)
            await pilot.press("escape")
            await pilot.pause()

    asyncio.run(scenario())


def test_tui_rich_markup_escaping_for_user_exception_and_glossary_text(tmp_path, monkeypatch):
    from textual.widgets import Input, RichLog, Static

    import stet.tui.commands as commands_module
    from stet.tui.app import StetApp
    from stet.tui.modals import BookSelectModal
    from stet.tui.state import SessionState

    async def scenario() -> None:
        state = SessionState.from_config(load_config(), output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            # Unknown commands echo raw user text into the markup-enabled RichLog.
            app.handle_command("/[/]")
            await pilot.pause()
            log_text = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            assert "/[/]" in log_text

            # Malformed shlex errors include exception text.
            def raise_syntax_error(_raw: str) -> list[str]:
                raise ValueError("bad [/] command")

            monkeypatch.setattr(commands_module.shlex, "split", raise_syntax_error)
            app.handle_command("anything")
            await pilot.pause()
            log_text = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            assert "bad [/] command" in log_text

            # Modal validation errors render bracketed paths literally.
            app.push_screen(BookSelectModal(app.state))
            await pilot.pause()
            assert isinstance(app.screen, BookSelectModal)
            app.screen.query_one("#book-path-input", Input).value = "/no/such/[bad].epub"
            app.screen._apply()
            await pilot.pause()
            book_error = str(app.screen.query_one("#book-error", Static).render())
            assert "[bad]" in book_error

            app.screen.query_one("#book-path-input", Input).value = "/no/such/[/].epub"
            app.screen._apply()
            await pilot.pause()
            book_error = str(app.screen.query_one("#book-error", Static).render())
            assert "[/]" in book_error
            await pilot.press("escape")
            await pilot.pause()

            # AI glossary output is interpolated into the log as escaped markup.
            app._apply_ai_glossary({"[x]": "[y]"})
            app._apply_ai_glossary({"[/]": "z"})
            await pilot.pause()
            log_text = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            assert "[x] -> [y]" in log_text
            assert "[/] -> z" in log_text

    asyncio.run(scenario())


def test_tui_priority_keybindings_do_not_stack_or_run_behind_modals(tmp_path, minimal_epub_path):
    import threading

    from stet.pipeline import ChapterReviewContext
    from stet.tui.app import StetApp
    from stet.tui.modals import BookSelectModal, ParagraphReviewModal
    from stet.tui.state import SessionState

    async def scenario() -> None:
        state = SessionState.from_config(load_config(), input_path=Path(minimal_epub_path), output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(120, 48)) as pilot:
            await pilot.press("ctrl+b")
            await pilot.pause()
            assert isinstance(app.screen, BookSelectModal)

            await pilot.press("ctrl+k")
            await pilot.pause()
            assert isinstance(app.screen, BookSelectModal)
            await pilot.press("ctrl+o")
            await pilot.pause()
            assert isinstance(app.screen, BookSelectModal)
            assert len(app.screen_stack) == 2

            await pilot.press("ctrl+r")
            await pilot.pause()
            assert app._pipeline_running is False

            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, BookSelectModal)

            ctx = ChapterReviewContext(
                chapter_index=0,
                source_path="chapter1.xhtml",
                originals=("Original.",),
                edited=("Edited.",),
            )
            app._pipeline_running = True
            app._cancel_event = threading.Event()
            app.push_screen(ParagraphReviewModal(ctx))
            await pilot.pause()
            assert isinstance(app.screen, ParagraphReviewModal)
            await pilot.press("ctrl+x")
            await pilot.pause()
            assert not app._cancel_event.is_set()
            await pilot.press("escape")
            await pilot.pause()

    asyncio.run(scenario())


def test_tui_model_modal_inherit_ignores_stale_disabled_role_inputs(tmp_path):
    from textual.widgets import Input

    from stet.tui.app import StetApp
    from stet.tui.modals import ModelConfigModal
    from stet.tui.state import SessionState

    async def scenario() -> None:
        cfg = load_config(editor=("https://editor.example/v1", "sk-editor-key", "editor-model"))
        state = SessionState.from_config(cfg, output_dir=tmp_path / "out")
        state.reviewer_inherit = True
        state.reviewer_base_url = "https://stale-reviewer.example/v1"
        state.reviewer_api_key = "stale-reviewer-key"
        state.reviewer_model = "stale-reviewer-model"
        state.fidelity_inherit = True
        state.fidelity_base_url = "https://stale-fidelity.example/v1"
        state.fidelity_api_key = "stale-fidelity-key"
        state.fidelity_model = "stale-fidelity-model"
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            await pilot.press("ctrl+k")
            await pilot.pause()
            assert isinstance(app.screen, ModelConfigModal)
            assert app.screen.query_one("#reviewer-url", Input).value == "https://stale-reviewer.example/v1"
            assert app.screen.query_one("#fidelity-url", Input).value == "https://stale-fidelity.example/v1"

            await pilot.click("#save-btn")
            await pilot.pause()

            assert app.state.reviewer_base_url == "https://editor.example/v1"
            assert app.state.reviewer_api_key == "sk-editor-key"
            assert app.state.reviewer_model == "editor-model"
            assert app.state.reviewer_temperature is None
            assert app.state.fidelity_base_url == "https://editor.example/v1"
            assert app.state.fidelity_api_key == "sk-editor-key"
            assert app.state.fidelity_model == "editor-model"

            # Disabling inheritance later must not resurrect the stale role values.
            app.state.reviewer_inherit = False
            app.state.fidelity_inherit = False
            editor_values = ("https://editor.example/v1", "sk-editor-key", "editor-model", None)
            assert app.state.effective_reviewer() == editor_values
            assert app.state.effective_fidelity() == editor_values

    asyncio.run(scenario())


def test_tui_profile_use_preserves_session_flags(tmp_path, minimal_epub_path):
    from stet.config import save_profile
    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    out_dir = tmp_path / "out"

    async def scenario() -> None:
        base = SessionState.from_config(load_config(), input_path=Path(minimal_epub_path), output_dir=out_dir)
        save_profile("flags-profile", base.to_stored_dict())
        base.bilingual = True
        base.update_language = True
        base.resume = False
        base.initial = 0
        base.final = 1
        app = StetApp(base, client_factory=_FakeLLMClient)
        async with app.run_test(size=(100, 48)) as pilot:
            cmd = app.query_one("#command-input")
            cmd.value = "/profile use flags-profile"
            await pilot.press("enter")
            await pilot.pause()

            assert app.state.book_path == Path(minimal_epub_path)
            assert app.state.initial == 0
            assert app.state.final == 1
            assert app.state.output_dir == str(out_dir)
            assert app.state.bilingual is True
            assert app.state.update_language is True
            assert app.state.resume is False

    asyncio.run(scenario())


def test_select_book_clears_stale_glossary_when_load_fails(monkeypatch, minimal_epub_path):
    from stet.tui.state import SessionState

    def failing_load(_path):
        raise RuntimeError("unreadable glossary")

    monkeypatch.setattr("stet.tui.state.load_glossary", failing_load)
    state = SessionState.from_config(load_config())
    state.glossary = {"Old": "Term"}
    state.select_book(Path(minimal_epub_path))
    assert state.glossary == {}
    assert state.book_path == Path(minimal_epub_path)


def test_paragraph_review_filters_changes_and_jumps_to_flags():
    from textual.widgets import TextArea

    from stet.models import FidelityCheck
    from stet.pipeline import ChapterReviewContext
    from stet.tui.app import StetApp
    from stet.tui.review import ParagraphReviewModal
    from stet.tui.state import SessionState

    async def scenario() -> None:
        app = StetApp(SessionState.from_config(load_config()))
        result = []
        ctx = ChapterReviewContext(
            0,
            "chapter.xhtml",
            ("Same", "Original", "Flagged"),
            ("Same", "Edited", "Flagged"),
            fidelity_check=FidelityCheck(
                has_issues=True,
                issue_type="omission",
                flagged_paragraphs=[2],
                issues="Detail omitted",
                recommendation="Restore detail",
            ),
        )
        async with app.run_test(size=(120, 48)) as pilot:
            modal = ParagraphReviewModal(ctx)
            app.push_screen(modal, result.append)
            await pilot.pause()
            assert modal.query_one("#paragraph-0").display
            await pilot.press("c")
            assert not modal.query_one("#paragraph-0").display
            assert modal.query_one("#paragraph-1").display
            assert not modal.query_one("#paragraph-2").display
            await pilot.press("f")
            assert modal.query_one("#paragraph-2").display
            assert modal.focused.id == "toggle-2"
            await pilot.click("#edit-2")
            await pilot.pause()
            app.screen.query_one(TextArea).load_text("My wording")
            await pilot.click("#apply-paragraph")
            await pilot.pause()
            modal.action_commit()
            await pilot.pause()
            assert result == [["Same", "Edited", "My wording"]]

    asyncio.run(scenario())


def test_chapter_row_colors_follow_progress(tmp_path, minimal_epub_path):
    from textual.widgets import DataTable

    from stet.pipeline import PipelineEvent
    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    async def scenario() -> None:
        state = SessionState.from_config(load_config(), input_path=Path(minimal_epub_path), output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(180, 48)) as pilot:
            table = app.query_one("#chapters", DataTable)

            def colors(index):
                return {getattr(cell, "style", "") for cell in table.get_row(str(index))}

            app._populate_for_run([0, 1])
            assert colors(1) == {""}
            await pilot.pause()
            for stage in ("editing", "reviewing", "fidelity", "re_editing"):
                app._handle_pipeline_event(PipelineEvent(stage, chapter_index=0, attempt=2))
                assert colors(0) == {"yellow"}
                assert str(table.get_cell("0", "attempt")) == "2"
            app._handle_pipeline_event(PipelineEvent("editing", chapter_index=1))
            for stage in ("accepted", "skipped", "kept_original"):
                app._handle_pipeline_event(PipelineEvent(stage, chapter_index=0, completed=1, total=2))
                assert colors(0) == {"green"}
                assert colors(1) == {"yellow"}
            await pilot.pause()
            assert "kept original" in table.render_line(1).text
            for line, color in ((1, "green"), (2, "yellow")):
                assert {part.style.color.name for part in table.render_line(line) if part.text.strip()} == {color}
            app._on_run_finished("cancelled")
            assert colors(1) == {""}
            app._refresh_ui()
            assert colors(0) == {"green"}
            assert str(table.get_cell("0", "status")) == "kept original"
            app.reset_run_state()
            app._refresh_ui()
            assert colors(0) == {""}

    asyncio.run(scenario())


def test_live_chapter_preview_during_edit_review_and_after_acceptance(tmp_path, minimal_epub_path):
    import threading

    from textual.widgets import DataTable, RichLog, Static

    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    edit = threading.Event()
    review = threading.Event()
    finish = threading.Event()
    calls = []

    class ControlledClient(_FakeLLMClient):
        def correct(self, text):
            calls.append("edit")
            assert (edit if len(calls) == 1 else finish).wait(15)
            return super().correct(text)

        def review(self, text_a, text_b):
            calls.append("review")
            if calls.count("review") == 2:
                assert review.wait(15)
            return super().review(text_a, text_b)

    async def scenario() -> None:
        state = SessionState.from_config(
            load_config(max_workers=1),
            input_path=Path(minimal_epub_path),
            output_dir=tmp_path / "out",
            opinion=True,
            fidelity=True,
            resume=False,
        )
        app = StetApp(state, client_factory=ControlledClient)
        async with app.run_test(size=(140, 50)) as pilot:
            table = app.query_one("#chapters", DataTable)

            async def wait_for(predicate):
                async with asyncio.timeout(6):
                    while not predicate():
                        await pilot.pause(0.05)

            def status():
                return str(app.screen.query_one("#live-status", Static).render())

            try:
                app.action_start_run()
                await wait_for(lambda: calls == ["edit"])
                await pilot.click(table, offset=(7, 1), times=2)
                await pilot.pause()
                assert app.screen.query("#live-status")
                assert "editing" in status()
                assert "Beginning" in str(app.screen.query_one("#original-0", Static).render())
                assert not app.screen.query("#commit-btn")
                edit.set()
                await wait_for(lambda: "reviewing" in status() and "1/4" in status())
                assert "Edited:" in str(app.screen.query_one("#edited-0", Static).render())
                review.set()
                await wait_for(lambda: "accepted" in status() and calls.count("edit") == 2)
                await pilot.press("escape")
                table.focus()
                await pilot.press("enter")
                await pilot.pause()
                assert "accepted" in status()
                assert app._pipeline_running
                with zipfile.ZipFile(tmp_path / "out" / "minimal.epub") as partial:
                    assert b"Edited:" in partial.read("OEBPS/chapter1.xhtml")
                    assert b"Edited:" not in partial.read("OEBPS/chapter2.xhtml")
                finish.set()
                await app.workers.wait_for_complete()
                await pilot.pause()
                assert "accepted" in status()
                assert not app._pipeline_running and calls.count("edit") == 2
                assert (tmp_path / "out" / "minimal.epub").is_file()
                await pilot.press("escape")
                log = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
                for action in ("edited", "reviewed", "accepted"):
                    assert f"Chapter 00 {action}" in log
                assert "Beginning" not in log
            finally:
                edit.set()
                review.set()
                finish.set()

    asyncio.run(scenario())


def test_console_reports_each_chapters_own_stages_without_feedback(tmp_path, minimal_epub_path):
    from textual.widgets import RichLog

    from stet.pipeline import PipelineEvent
    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    async def scenario() -> None:
        state = SessionState.from_config(load_config(), input_path=Path(minimal_epub_path), output_dir=tmp_path / "out")
        app = StetApp(state, client_factory=_FakeLLMClient)
        async with app.run_test(size=(140, 48)) as pilot:
            for stage, index, attempt in (
                ("editing", 0, 1),
                ("editing", 1, 1),
                ("reviewing", 0, 1),
                ("accepted", 1, 1),
                ("fidelity", 0, 1),
                ("re_editing", 0, 2),
                ("kept_original", 0, 3),
            ):
                app._handle_pipeline_event(
                    PipelineEvent(stage, chapter_index=index, attempt=attempt, message="private")
                )
            await pilot.pause()
            log = "\n".join(line.text for line in app.query_one("#log", RichLog).lines)
            assert "Chapter 00 edited" in log and "Chapter 00 reviewed" in log
            assert "Chapter 00 re-editing (2/3)" in log and "Chapter 00 kept original" in log
            assert "Chapter 01 accepted" in log and "Chapter 01 reviewed" not in log
            assert "private" not in log

    asyncio.run(scenario())


def test_cancel_then_reopen_chapter_with_bracketed_diff(minimal_epub_path, tmp_path):
    import threading

    from textual.widgets import DataTable, Static

    from stet.epub import EpubParser
    from stet.pipeline import ChapterReviewContext
    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    async def scenario():
        state = SessionState.from_config(load_config(), input_path=Path(minimal_epub_path), output_dir=tmp_path)
        app = StetApp(state)
        async with app.run_test(size=(158, 80)) as pilot:
            original = "[System: Warning] [Hero] [/]"
            edited = "[System: Alert] [Hero] [/]"
            app._last_book = EpubParser().parse(Path(minimal_epub_path))
            app._store_chapter_review(
                ChapterReviewContext(
                    chapter_index=0,
                    source_path="chapter.xhtml",
                    originals=(original,),
                    edited=(edited,),
                )
            )
            app._pipeline_running = True
            app._cancel_event = threading.Event()
            await pilot.press("ctrl+x")
            assert app._cancel_event.is_set()
            app._on_run_finished("cancelled")
            await pilot.click(app.query_one("#chapters", DataTable), offset=(7, 1), times=2)
            await pilot.pause()
            assert str(app.screen.query_one("#original-0", Static).render()) == original
            assert str(app.screen.query_one("#edited-0", Static).render()) == edited

    asyncio.run(scenario())


def test_command_history_restores_draft_and_leaves_table_navigation_alone(tmp_path, minimal_epub_path):
    from textual.widgets import DataTable, Input

    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    async def scenario():
        state = SessionState.from_config(load_config(), input_path=Path(minimal_epub_path), output_dir=tmp_path)
        app = StetApp(state)
        async with app.run_test(size=(140, 48)) as pilot:
            prompt = app.query_one("#command-input", Input)
            await pilot.press("up", "down")
            assert prompt.value == ""
            for line in ("/workers 1", "/workers 2", "   "):
                prompt.value = line
                await pilot.press("enter")
            prompt.value = "/lang"
            await pilot.press("up")
            assert prompt.value == "/workers 2"
            assert prompt.cursor_position == len(prompt.value)
            await pilot.press("up", "up")
            assert prompt.value == "/workers 1"
            assert state.max_workers == 2
            await pilot.press("down")
            assert prompt.value == "/workers 2"
            await pilot.press("down", "down")
            assert prompt.value == "/lang"
            await pilot.press("up", "backspace", "3", "enter")
            assert state.max_workers == 3
            await pilot.press("up")
            assert prompt.value == "/workers 3"
            await pilot.press("up")
            assert prompt.value == "/workers 2"
            table = app.query_one("#chapters", DataTable)
            table.focus()
            await pilot.press("down")
            assert table.cursor_row == 1
            assert prompt.value == "/workers 2"

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel_first", [False, True])
def test_reedit_accepted_chapter_during_run_or_after_cancel(tmp_path, minimal_epub_path, cancel_first):
    import threading

    from textual.widgets import DataTable

    from stet.epub import EpubParser
    from stet.tui.app import StetApp
    from stet.tui.state import SessionState

    waiting, release = threading.Event(), threading.Event()
    calls = []

    class Editor(_FakeLLMClient):
        def correct(self, text):
            calls.append(text)
            if len(calls) == 2:
                waiting.set()
                assert release.wait(10)
            return [p + ("!" if len(calls) == 3 else ".") for p in text.split("\n\n")]

    async def scenario():
        state = SessionState.from_config(
            load_config(max_workers=1),
            input_path=Path(minimal_epub_path),
            output_dir=tmp_path / "out",
            opinion=False,
            fidelity=False,
        )
        app = StetApp(state, client_factory=Editor)
        async with app.run_test(size=(140, 50)) as pilot:
            app.action_start_run()
            try:
                assert await asyncio.to_thread(waiting.wait, 5)
                if cancel_first:
                    await pilot.press("ctrl+x")
                    release.set()
                    await app.workers.wait_for_complete()
                table = app.query_one("#chapters", DataTable)
                await pilot.click(table, offset=(7, 1), times=2)
                await pilot.pause()
                assert app.screen.query("#reedit-btn")
                await pilot.click("#reedit-btn")
                await pilot.pause()
                if not cancel_first:
                    assert len(calls) == 2
            finally:
                release.set()
                await app.workers.wait_for_complete()
            assert len(calls) == 3 and calls[0] == calls[2]
            if cancel_first:
                app.action_start_run()
                await app.workers.wait_for_complete()
                assert len(calls) == 4
            chapters = EpubParser().parse(str(tmp_path / "out" / "minimal.epub")).chapters
            assert chapters[0].paragraphs[0].endswith("!")
            assert chapters[1].paragraphs[0].endswith(".")
            assert app._chapter_reviews[0].edited[0] == chapters[0].paragraphs[0]
            assert len(app._last_report.chapters) == 2

    asyncio.run(scenario())
