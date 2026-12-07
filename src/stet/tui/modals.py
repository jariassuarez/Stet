"""Modal dialogs for book selection, model/API configuration, and editing options."""

import difflib
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import cast

from rich.markup import escape as escape_markup
from textual import work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Input,
    Label,
    ListItem,
    ListView,
    RichLog,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
)

from stet.guards import paragraph_similarity
from stet.llm import list_models
from stet.pipeline import ChapterReviewContext
from stet.prompts import validate_intensity, validate_language
from stet.tui.state import SessionState, discover_epubs

ModelFetcher = Callable[[str, str], list[str]]


def _parse_optional_temp(raw: str, label: str) -> float | None:
    text = raw.strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"{label} temperature must be a number between 0.0 and 2.0") from exc
    if not math.isfinite(value) or not (0.0 <= value <= 2.0):
        raise ValueError(f"{label} temperature must be between 0.0 and 2.0")
    return value


class BookSelectModal(ModalScreen[bool]):
    """Select an EPUB file, chapter range, and output directory."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, state: SessionState) -> None:
        super().__init__()
        self._state = state
        self._epubs: list[Path] = []

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-card"):
            yield Static("Select Book & Output", classes="modal-title")
            yield Label("Directory to scan for EPUBs", classes="field-label")
            with Horizontal(classes="row"):
                yield Input(value=self._state.books_dir, id="dir-input", placeholder="books")
                yield Button("Scan", id="scan-btn")
            yield ListView(id="epub-list")
            yield Label("Or enter EPUB file path directly", classes="field-label")
            yield Input(
                value=str(self._state.book_path) if self._state.book_path else "",
                id="book-path-input",
                placeholder="/path/to/book.epub",
            )
            yield Label("Output directory", classes="field-label")
            yield Input(value=self._state.output_dir, id="output-dir-input", placeholder="output")
            yield Label("Chapter range (0-based; final = 0 means through the end)", classes="field-label")
            with Horizontal(classes="row"):
                yield Input(value=str(self._state.initial), id="initial-input", placeholder="Initial (0)")
                yield Input(value=str(self._state.final), id="final-input", placeholder="Final (0 = end)")
            with Horizontal(classes="switch-row"):
                yield Switch(value=self._state.no_copy, id="no-copy-switch")
                yield Label("Update existing output EPUB (--no-copy)", classes="switch-label")
            yield Static("", id="book-error", classes="error-text")
            with Horizontal(classes="modal-actions"):
                yield Button("Cancel", id="cancel-btn")
                yield Button("Apply", variant="primary", id="apply-btn")

    def on_mount(self) -> None:
        self._refresh_list(Path(self._state.books_dir))

    def _refresh_list(self, directory: Path) -> None:
        list_view = self.query_one("#epub-list", ListView)
        list_view.clear()
        self._epubs = discover_epubs(directory)
        if not self._epubs:
            list_view.append(ListItem(Label(f"(No .epub files in {directory})")))
            return
        for epub in self._epubs:
            list_view.append(ListItem(Label(epub.name)))

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        index = event.list_view.index
        if index is not None and 0 <= index < len(self._epubs):
            self.query_one("#book-path-input", Input).value = str(self._epubs[index])

    def action_cancel(self) -> None:
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel-btn":
            self.dismiss(False)
        elif event.button.id == "scan-btn":
            directory = Path(self.query_one("#dir-input", Input).value.strip() or ".")
            self._refresh_list(directory)
        elif event.button.id == "apply-btn":
            self._apply()

    def _apply(self) -> None:
        error = self.query_one("#book-error", Static)
        try:
            raw_book = self.query_one("#book-path-input", Input).value.strip()
            if not raw_book:
                raise ValueError("Select or enter an EPUB file path")
            initial = int(self.query_one("#initial-input", Input).value.strip() or "0")
            final = int(self.query_one("#final-input", Input).value.strip() or "0")
            output_dir = self.query_one("#output-dir-input", Input).value.strip() or "output"
            books_dir = self.query_one("#dir-input", Input).value.strip() or "books"

            self._state.select_book(Path(raw_book))
            count = self._state.chapter_count
            if not (0 <= initial <= count) or not (0 <= final <= count):
                raise ValueError(f"Chapter range must be within 0..{count}")
            stop = final or count
            if stop < initial:
                raise ValueError("Final chapter must be >= initial chapter")

            self._state.books_dir = books_dir
            self._state.output_dir = output_dir
            self._state.initial = initial
            self._state.final = final
            self._state.no_copy = self.query_one("#no-copy-switch", Switch).value
        except Exception as exc:
            error.update(str(exc))
            return
        self.dismiss(True)


class ModelConfigModal(ModalScreen[bool]):
    """Configure provider URL, API key, model, and temperature per role."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, state: SessionState, *, model_fetcher: ModelFetcher = list_models) -> None:
        super().__init__()
        self._state = state
        self._model_fetcher = model_fetcher
        self._last_fetched: dict[str, tuple[str, str]] = {}
        self._fetched_models: dict[str, list[str]] = {}

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-card"):
            yield Static("Providers, API Keys & Models", classes="modal-title")
            with TabbedContent(id="model-tabs"):
                with TabPane("Editor", id="tab-editor"):
                    yield Label("Base URL", classes="field-label")
                    yield Input(value=self._state.editor_base_url, id="editor-url")
                    yield Label("API Key (masked)", classes="field-label")
                    with Horizontal(classes="row"):
                        yield Input(value=self._state.editor_api_key, password=True, id="editor-key")
                        yield Button("Fetch models", id="editor-fetch-btn")
                    yield Label("Model", classes="field-label")
                    yield Input(value=self._state.editor_model, id="editor-model")
                    yield Select[str](options=[], allow_blank=True, id="editor-model-select")
                    yield Label("Temperature (0.0-2.0, blank = provider default)", classes="field-label")
                    yield Input(
                        value="" if self._state.editor_temperature is None else str(self._state.editor_temperature),
                        id="editor-temp",
                        placeholder="default",
                    )
                with TabPane("Reviewer", id="tab-reviewer"):
                    with Horizontal(classes="switch-row"):
                        yield Switch(value=self._state.reviewer_inherit, id="reviewer-inherit")
                        yield Label("Inherit settings from Editor", classes="switch-label")
                    yield Label("Base URL", classes="field-label")
                    yield Input(value=self._state.reviewer_base_url, id="reviewer-url")
                    yield Label("API Key (masked)", classes="field-label")
                    with Horizontal(classes="row"):
                        yield Input(value=self._state.reviewer_api_key, password=True, id="reviewer-key")
                        yield Button("Fetch models", id="reviewer-fetch-btn")
                    yield Label("Model", classes="field-label")
                    yield Input(value=self._state.reviewer_model, id="reviewer-model")
                    yield Select[str](options=[], allow_blank=True, id="reviewer-model-select")
                    yield Label("Temperature (0.0-2.0, blank = provider default)", classes="field-label")
                    yield Input(
                        value="" if self._state.reviewer_temperature is None else str(self._state.reviewer_temperature),
                        id="reviewer-temp",
                        placeholder="default",
                    )
                with TabPane("Fidelity", id="tab-fidelity"):
                    with Horizontal(classes="switch-row"):
                        yield Switch(value=self._state.fidelity_inherit, id="fidelity-inherit")
                        yield Label("Inherit settings from Reviewer", classes="switch-label")
                    yield Label("Base URL", classes="field-label")
                    yield Input(value=self._state.fidelity_base_url, id="fidelity-url")
                    yield Label("API Key (masked)", classes="field-label")
                    with Horizontal(classes="row"):
                        yield Input(value=self._state.fidelity_api_key, password=True, id="fidelity-key")
                        yield Button("Fetch models", id="fidelity-fetch-btn")
                    yield Label("Model", classes="field-label")
                    yield Input(value=self._state.fidelity_model, id="fidelity-model")
                    yield Select[str](options=[], allow_blank=True, id="fidelity-model-select")
                    yield Label("Temperature (0.0-2.0, blank = provider default)", classes="field-label")
                    yield Input(
                        value="" if self._state.fidelity_temperature is None else str(self._state.fidelity_temperature),
                        id="fidelity-temp",
                        placeholder="default",
                    )
            yield Static("", id="model-error", classes="error-text")
            with Horizontal(classes="modal-actions"):
                yield Button("Cancel", id="cancel-btn")
                yield Button("Apply to all", id="apply-all-btn")
                yield Button("Apply (session)", id="apply-btn")
                yield Button("Save to config", variant="primary", id="save-btn")

    def on_mount(self) -> None:
        for role in ("editor", "reviewer", "fidelity"):
            self.query_one(f"#{role}-model-select", Select).display = False
        self._sync_role_disabled("reviewer", self._state.reviewer_inherit)
        self._sync_role_disabled("fidelity", self._state.fidelity_inherit)

    def _sync_role_disabled(self, role: str, disabled: bool) -> None:
        for suffix in ("url", "key", "model", "temp"):
            self.query_one(f"#{role}-{suffix}", Input).disabled = disabled
        self.query_one(f"#{role}-model-select", Select).disabled = disabled
        self.query_one(f"#{role}-fetch-btn", Button).disabled = disabled

    def on_switch_changed(self, event: Switch.Changed) -> None:
        if event.switch.id == "reviewer-inherit":
            self._sync_role_disabled("reviewer", event.value)
        elif event.switch.id == "fidelity-inherit":
            self._sync_role_disabled("fidelity", event.value)

    def _role_for_credential_input(self, input_id: str | None) -> str | None:
        if not input_id:
            return None
        for role in ("editor", "reviewer", "fidelity"):
            if input_id in (f"{role}-url", f"{role}-key"):
                return role
        return None

    def on_input_submitted(self, event: Input.Submitted) -> None:
        role = self._role_for_credential_input(event.input.id)
        if role is not None:
            self._maybe_fetch_models(role, force=True)

    def on_input_blurred(self, event: Input.Blurred) -> None:
        role = self._role_for_credential_input(event.input.id)
        if role is not None:
            self._maybe_fetch_models(role, force=False)

    def on_select_changed(self, event: Select.Changed) -> None:
        select_id = event.select.id
        if not select_id or not select_id.endswith("-model-select"):
            return
        role = select_id.removesuffix("-model-select")
        if isinstance(event.value, str) and event.value:
            self.query_one(f"#{role}-model", Input).value = event.value

    def _maybe_fetch_models(self, role: str, *, force: bool) -> None:
        url = self.query_one(f"#{role}-url", Input).value.strip()
        key = self.query_one(f"#{role}-key", Input).value.strip()
        if not url or not key:
            return
        if not force and self._last_fetched.get(role) == (url, key):
            return
        self._last_fetched[role] = (url, key)
        self._fetch_models_worker(role, url, key)

    @work(thread=True)
    def _fetch_models_worker(self, role: str, url: str, key: str) -> None:
        try:
            models = self._model_fetcher(url, key)
        except Exception as exc:
            self.app.call_from_thread(self._on_models_fetch_failed, role, type(exc).__name__)
            return
        self.app.call_from_thread(self._on_models_fetched, role, models)

    def _on_models_fetched(self, role: str, models: list[str]) -> None:
        model_input = self.query_one(f"#{role}-model", Input)
        model_select = self.query_one(f"#{role}-model-select", Select)
        error = self.query_one("#model-error", Static)
        if not models:
            model_input.display = True
            model_select.display = False
            error.update("No models returned by endpoint; enter a model name manually.")
            return
        self._fetched_models[role] = list(models)
        current = model_input.value.strip()
        chosen = current if current in models else models[0]
        model_select.set_options([(name, name) for name in models])
        model_select.value = chosen
        model_input.value = chosen
        model_input.display = False
        model_select.display = True
        error.update("")

    def _on_models_fetch_failed(self, role: str, error_type: str) -> None:
        self.query_one(f"#{role}-model", Input).display = True
        self.query_one(f"#{role}-model-select", Select).display = False
        self.query_one("#model-error", Static).update(
            f"Could not fetch models ({error_type}); enter a model name manually."
        )

    def action_cancel(self) -> None:
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if button_id == "cancel-btn":
            self.dismiss(False)
        elif button_id == "apply-all-btn":
            self._apply_to_all()
        elif button_id == "apply-btn":
            self._apply(persist=False)
        elif button_id == "save-btn":
            self._apply(persist=True)
        elif button_id and button_id.endswith("-fetch-btn"):
            role = button_id.removesuffix("-fetch-btn")
            self._maybe_fetch_models(role, force=True)

    def _apply_to_all(self) -> None:
        error = self.query_one("#model-error", Static)
        try:
            active_tab = self.query_one("#model-tabs", TabbedContent).active
            role_map = {"tab-editor": "editor", "tab-reviewer": "reviewer", "tab-fidelity": "fidelity"}
            source = role_map.get(active_tab, "editor")

            url = self.query_one(f"#{source}-url", Input).value.strip()
            key = self.query_one(f"#{source}-key", Input).value.strip()
            model = self.query_one(f"#{source}-model", Input).value.strip()
            raw_temp = self.query_one(f"#{source}-temp", Input).value.strip()
            if not url or not model:
                raise ValueError("Base URL and model are required to apply to all roles")
            _parse_optional_temp(raw_temp, source.capitalize())

            source_models = self._fetched_models.get(source)
            for role in ("editor", "reviewer", "fidelity"):
                self.query_one(f"#{role}-url", Input).value = url
                self.query_one(f"#{role}-key", Input).value = key
                self.query_one(f"#{role}-model", Input).value = model
                self.query_one(f"#{role}-temp", Input).value = raw_temp
                if source_models:
                    self._on_models_fetched(role, source_models)

            self.query_one("#reviewer-inherit", Switch).value = True
            self.query_one("#fidelity-inherit", Switch).value = True
            error.update("")
            self.notify("Applied provider settings to Editor, Reviewer, and Fidelity")
        except Exception as exc:
            error.update(str(exc))

    def _apply(self, *, persist: bool) -> None:
        error = self.query_one("#model-error", Static)
        try:
            editor_url = self.query_one("#editor-url", Input).value.strip()
            editor_key = self.query_one("#editor-key", Input).value.strip()
            editor_model = self.query_one("#editor-model", Input).value.strip()
            if not editor_url or not editor_model:
                raise ValueError("Editor base URL and model are required")
            editor_temp = _parse_optional_temp(self.query_one("#editor-temp", Input).value, "Editor")

            rev_inherit = self.query_one("#reviewer-inherit", Switch).value
            rev_url = self.query_one("#reviewer-url", Input).value.strip() or editor_url
            rev_key = self.query_one("#reviewer-key", Input).value.strip() or editor_key
            rev_model = self.query_one("#reviewer-model", Input).value.strip() or editor_model
            rev_temp = (
                editor_temp
                if rev_inherit
                else _parse_optional_temp(self.query_one("#reviewer-temp", Input).value, "Reviewer")
            )

            fid_inherit = self.query_one("#fidelity-inherit", Switch).value
            fid_url = self.query_one("#fidelity-url", Input).value.strip() or rev_url
            fid_key = self.query_one("#fidelity-key", Input).value.strip() or rev_key
            fid_model = self.query_one("#fidelity-model", Input).value.strip() or rev_model
            fid_temp = (
                rev_temp
                if fid_inherit
                else _parse_optional_temp(self.query_one("#fidelity-temp", Input).value, "Fidelity")
            )

            self._state.editor_base_url = editor_url
            self._state.editor_api_key = editor_key
            self._state.editor_model = editor_model
            self._state.editor_temperature = editor_temp
            self._state.reviewer_inherit = rev_inherit
            self._state.reviewer_base_url = rev_url
            self._state.reviewer_api_key = rev_key
            self._state.reviewer_model = rev_model
            self._state.reviewer_temperature = rev_temp
            self._state.fidelity_inherit = fid_inherit
            self._state.fidelity_base_url = fid_url
            self._state.fidelity_api_key = fid_key
            self._state.fidelity_model = fid_model
            self._state.fidelity_temperature = fid_temp

            if persist:
                self._state.save()
        except Exception as exc:
            error.update(str(exc))
            return
        self.dismiss(True)


class OptionsModal(ModalScreen[bool]):
    """Configure target language, edit intensity, temperature, workers, and quality checks."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, state: SessionState) -> None:
        super().__init__()
        self._state = state

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-card"):
            yield Static("Editing & Translation Options", classes="modal-title")
            yield Label("Target language (e.g. English, Spanish, French, Japanese)", classes="field-label")
            yield Input(value=self._state.target_language, id="language-input")
            yield Label("Edit intensity (how much to change)", classes="field-label")
            yield Select[str](
                options=[
                    ("Light — proofread grammar, typos & watermarks only", "light"),
                    ("Balanced — natural fluent prose (default)", "balanced"),
                    ("Deep — heavy literary polish & restructuring", "deep"),
                ],
                value=self._state.edit_intensity,
                allow_blank=False,
                id="intensity-select",
            )
            yield Label("Editor temperature (0.0-2.0, blank = provider default)", classes="field-label")
            yield Input(
                value="" if self._state.editor_temperature is None else str(self._state.editor_temperature),
                id="temp-input",
                placeholder="default",
            )
            yield Label("Max parallel workers", classes="field-label")
            yield Input(value=str(self._state.max_workers), id="workers-input")
            with Horizontal(classes="switch-row"):
                yield Switch(value=self._state.opinion, id="opinion-switch")
                yield Label("Style review (compare original vs edited)", classes="switch-label")
            with Horizontal(classes="switch-row"):
                yield Switch(value=self._state.fidelity, id="fidelity-switch")
                yield Label("Fidelity check (detect omissions & name changes)", classes="switch-label")
            with Horizontal(classes="switch-row"):
                yield Switch(value=self._state.manual_review, id="manual-review-switch")
                yield Label("Manual review (side-by-side paragraph diff before commit)", classes="switch-label")
            yield Static("", id="options-error", classes="error-text")
            with Horizontal(classes="modal-actions"):
                yield Button("Cancel", id="cancel-btn")
                yield Button("Apply (session)", id="apply-btn")
                yield Button("Save to config", variant="primary", id="save-btn")

    def action_cancel(self) -> None:
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel-btn":
            self.dismiss(False)
        elif event.button.id == "apply-btn":
            self._apply(persist=False)
        elif event.button.id == "save-btn":
            self._apply(persist=True)

    def _apply(self, *, persist: bool) -> None:
        error = self.query_one("#options-error", Static)
        try:
            language = validate_language(self.query_one("#language-input", Input).value)
            selected = self.query_one("#intensity-select", Select).value
            intensity = validate_intensity(cast(str, selected))
            temperature = _parse_optional_temp(self.query_one("#temp-input", Input).value, "Editor")
            workers = int(self.query_one("#workers-input", Input).value.strip())
            if workers < 1:
                raise ValueError("Max workers must be at least 1")

            self._state.target_language = language
            self._state.edit_intensity = intensity
            self._state.editor_temperature = temperature
            self._state.max_workers = workers
            self._state.opinion = self.query_one("#opinion-switch", Switch).value
            self._state.fidelity = self.query_one("#fidelity-switch", Switch).value
            self._state.manual_review = self.query_one("#manual-review-switch", Switch).value

            if persist:
                self._state.save()
        except Exception as exc:
            error.update(str(exc))
            return
        self.dismiss(True)


class DiffPreviewModal(ModalScreen[None]):
    """Scrollable before/after diff preview for a single chapter."""

    BINDINGS = [("escape", "close", "Close")]

    def __init__(
        self,
        *,
        chapter_index: int,
        chapter_name: str,
        originals: list[str],
        edited: list[str],
        guard_note: str | None = None,
    ) -> None:
        super().__init__()
        self._chapter_index = chapter_index
        self._chapter_name = chapter_name
        self._originals = originals
        self._edited = edited
        self._guard_note = guard_note

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-card diff-card"):
            yield Static(
                f"Diff Preview — Chapter {self._chapter_index:02d} ({self._chapter_name})",
                classes="modal-title",
            )
            yield Static(self._summary_line(), id="diff-summary")
            yield RichLog(id="diff-log", highlight=False, markup=True, wrap=True)
            with Horizontal(classes="modal-actions"):
                yield Button("Close", variant="primary", id="close-btn")

    def _summary_line(self) -> str:
        total = len(self._originals)
        if len(self._edited) != total:
            return f"[yellow]Paragraph count mismatch: {total} original vs {len(self._edited)} edited[/]"
        changed = sum(1 for o, n in zip(self._originals, self._edited, strict=True) if o != n)
        sims = [paragraph_similarity(o, n) for o, n in zip(self._originals, self._edited, strict=True) if n.strip()]
        avg_sim = (sum(sims) / len(sims)) if sims else 1.0
        note = f" · [yellow]Guard: {self._guard_note}[/]" if self._guard_note else " · [green]Guards OK[/]"
        return f"{changed}/{total} paragraphs changed · avg similarity {avg_sim:.0%}{note}"

    def on_mount(self) -> None:
        log = self.query_one("#diff-log", RichLog)
        if len(self._originals) != len(self._edited):
            log.write(
                f"[yellow]Cannot align diff: {len(self._originals)} original vs {len(self._edited)} edited paragraphs.[/]"
            )
            return
        for idx, (orig, new) in enumerate(zip(self._originals, self._edited, strict=True)):
            if orig == new:
                log.write(f"[dim][{idx}] (unchanged) {orig}[/]")
            elif not new.strip():
                log.write(f"[red]- [{idx}] {orig}[/]\n[yellow]+ [{idx}] (removed watermark)[/]")
            else:
                sim = paragraph_similarity(orig, new)
                log.write(f"[red]- [{idx}] {orig}[/]\n[green]+ [{idx}] {new}[/]\n[dim]  similarity {sim:.0%}[/]")

    def action_close(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "close-btn":
            self.dismiss(None)


_WORD_TOKEN_RE = re.compile(r"\S+|\s+")


def highlight_side_by_side_diff(original: str, edited: str) -> tuple[str, str]:
    """Build Rich-markup side-by-side word diff strings for original (left) and edited (right)."""
    if not edited.strip():
        return (f"[bold red]{escape_markup(original)}[/]", "[yellow italic](removed watermark)[/]")
    if original == edited:
        escaped = escape_markup(original)
        return (escaped, escaped)

    orig_tokens = _WORD_TOKEN_RE.findall(original)
    edit_tokens = _WORD_TOKEN_RE.findall(edited)
    matcher = difflib.SequenceMatcher(None, orig_tokens, edit_tokens, autojunk=False)
    left_parts: list[str] = []
    right_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        orig_seg = escape_markup("".join(orig_tokens[i1:i2]))
        edit_seg = escape_markup("".join(edit_tokens[j1:j2]))
        if tag == "equal":
            left_parts.append(orig_seg)
            right_parts.append(edit_seg)
        elif tag == "delete":
            left_parts.append(f"[bold red on #3d181e]{orig_seg}[/]")
        elif tag == "insert":
            right_parts.append(f"[bold green on #153624]{edit_seg}[/]")
        elif tag == "replace":
            left_parts.append(f"[bold red on #3d181e]{orig_seg}[/]")
            right_parts.append(f"[bold green on #153624]{edit_seg}[/]")
    return ("".join(left_parts), "".join(right_parts))


class ParagraphReviewModal(ModalScreen[list[str] | None]):
    """Interactive side-by-side paragraph diff reviewer with reviewer & fidelity verdicts."""

    BINDINGS = [
        ("escape", "cancel", "Cancel"),
        ("left", "prev_paragraph", "Prev"),
        ("p", "prev_paragraph", "Prev"),
        ("right", "next_paragraph", "Next"),
        ("n", "next_paragraph", "Next"),
        ("a", "accept_current", "Accept"),
        ("k", "keep_current", "Keep orig"),
        ("A", "accept_all", "Accept all"),
        ("K", "keep_all", "Keep all"),
        ("enter", "commit", "Commit"),
    ]

    def __init__(self, ctx: ChapterReviewContext) -> None:
        super().__init__()
        self._ctx = ctx
        self._index = 0
        default_accept = ctx.auto_outcome == "accepted"
        self._accepted: list[bool] = [default_accept for _ in ctx.originals]

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-card review-card"):
            yield Static("", id="review-title", classes="modal-title")
            yield Static("", id="review-verdicts")
            with Horizontal(id="review-split"):
                with Vertical(id="review-left-pane", classes="review-pane"):
                    yield Static("Original (Left)", classes="pane-title")
                    yield RichLog(id="review-left", highlight=False, markup=True, wrap=True)
                with Vertical(id="review-right-pane", classes="review-pane"):
                    yield Static("Edited (Right)", classes="pane-title")
                    yield RichLog(id="review-right", highlight=False, markup=True, wrap=True)
            yield Static("", id="review-status")
            with Horizontal(classes="modal-actions"):
                yield Button("Prev (p)", id="prev-btn")
                yield Button("Next (n)", id="next-btn")
                yield Button("Accept (a)", variant="success", id="accept-btn")
                yield Button("Keep orig (k)", variant="warning", id="keep-btn")
            with Horizontal(classes="modal-actions"):
                yield Button("Accept all (A)", id="accept-all-btn")
                yield Button("Keep all (K)", id="keep-all-btn")
                yield Button("Cancel", id="cancel-btn")
                yield Button("Commit chapter", variant="primary", id="commit-btn")

    def on_mount(self) -> None:
        self._render_current()

    def _verdicts_markup(self) -> str:
        lines: list[str] = []
        verdict = self._ctx.review_verdict
        if verdict is None:
            lines.append("[dim]Reviewer:[/] not run")
        else:
            winner = "[green]TEXT_B (edited)[/]" if verdict.better == "TEXT_B" else "[yellow]TEXT_A (original)[/]"
            detail = escape_markup(verdict.comparison or verdict.reasoning or "")
            rec = f" · [cyan]{escape_markup(verdict.recommendation)}[/]" if verdict.recommendation else ""
            lines.append(f"[bold]Reviewer:[/] {winner} — {detail}{rec}")

        fidelity = self._ctx.fidelity_check
        if fidelity is None:
            lines.append("[dim]Fidelity:[/] not run")
        elif not fidelity.has_issues:
            lines.append("[bold]Fidelity:[/] [green]OK[/]")
        else:
            flagged = ", ".join(str(i) for i in fidelity.flagged_paragraphs) if fidelity.flagged_paragraphs else "none"
            issue = escape_markup(fidelity.issues or fidelity.recommendation or "Issue detected")
            lines.append(
                f"[bold]Fidelity:[/] [yellow]ISSUE ({escape_markup(fidelity.issue_type)}, flagged: {flagged})[/] — {issue}"
            )

        if self._ctx.guard_note:
            lines.append(f"[bold]Guards:[/] [yellow]{escape_markup(self._ctx.guard_note)}[/]")
        else:
            lines.append("[bold]Guards:[/] [green]OK[/]")
        return "\n".join(lines)

    def _render_current(self) -> None:
        total = len(self._ctx.originals)
        name = Path(self._ctx.source_path).name or self._ctx.source_path
        self.query_one("#review-title", Static).update(
            f"Manual Review — Chapter {self._ctx.chapter_index:02d} ({name}) — Paragraph {self._index + 1}/{total}"
        )
        self.query_one("#review-verdicts", Static).update(self._verdicts_markup())

        left_log = self.query_one("#review-left", RichLog)
        right_log = self.query_one("#review-right", RichLog)
        left_log.clear()
        right_log.clear()

        if total == 0:
            self.query_one("#review-status", Static).update("[dim]Empty chapter[/]")
            return

        orig = self._ctx.originals[self._index]
        edited = self._ctx.edited[self._index]
        left_markup, right_markup = highlight_side_by_side_diff(orig, edited)
        left_log.write(left_markup)
        right_log.write(right_markup)

        accepted_count = sum(1 for flag in self._accepted if flag)
        decision_badge = (
            "[bold green]ACCEPTED (edited)[/]" if self._accepted[self._index] else "[bold yellow]KEPT ORIGINAL[/]"
        )
        sim = paragraph_similarity(orig, edited) if edited.strip() else 0.0
        flagged_badge = ""
        if (
            self._ctx.fidelity_check is not None
            and self._ctx.fidelity_check.has_issues
            and self._index in self._ctx.fidelity_check.flagged_paragraphs
        ):
            flagged_badge = " · [bold red]FLAGGED BY FIDELITY[/]"
        self.query_one("#review-status", Static).update(
            f"Paragraph {self._index}: {decision_badge} · similarity {sim:.0%}{flagged_badge} "
            f"· {accepted_count}/{total} accepted"
        )

    def action_prev_paragraph(self) -> None:
        if self._index > 0:
            self._index -= 1
            self._render_current()

    def action_next_paragraph(self) -> None:
        if self._index + 1 < len(self._ctx.originals):
            self._index += 1
            self._render_current()

    def action_accept_current(self) -> None:
        if not self._ctx.originals:
            return
        self._accepted[self._index] = True
        if self._index + 1 < len(self._ctx.originals):
            self._index += 1
        self._render_current()

    def action_keep_current(self) -> None:
        if not self._ctx.originals:
            return
        self._accepted[self._index] = False
        if self._index + 1 < len(self._ctx.originals):
            self._index += 1
        self._render_current()

    def action_accept_all(self) -> None:
        self._accepted = [True for _ in self._ctx.originals]
        self._render_current()

    def action_keep_all(self) -> None:
        self._accepted = [False for _ in self._ctx.originals]
        self._render_current()

    def action_commit(self) -> None:
        chosen = [
            edited if keep_edited else orig
            for orig, edited, keep_edited in zip(self._ctx.originals, self._ctx.edited, self._accepted, strict=True)
        ]
        self.dismiss(chosen)

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        handlers = {
            "prev-btn": self.action_prev_paragraph,
            "next-btn": self.action_next_paragraph,
            "accept-btn": self.action_accept_current,
            "keep-btn": self.action_keep_current,
            "accept-all-btn": self.action_accept_all,
            "keep-all-btn": self.action_keep_all,
            "commit-btn": self.action_commit,
            "cancel-btn": self.action_cancel,
        }
        handler = handlers.get(event.button.id or "")
        if handler is not None:
            handler()
