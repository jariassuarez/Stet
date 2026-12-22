"""Modal dialogs for book selection, model/API configuration, and editing options."""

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
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
)

from stet.config import parse_temperature
from stet.llm import list_models
from stet.prompts import validate_intensity, validate_language, validate_mode
from stet.tui.review import DiffPreviewModal, ParagraphReviewModal, highlight_side_by_side_diff
from stet.tui.state import SessionState, discover_epubs, inspect_epub
from stet.utils import validate_chapter_range

ModelFetcher = Callable[[str, str], list[str]]

__all__ = [
    "BookSelectModal",
    "DiffPreviewModal",
    "ModelConfigModal",
    "ModelFetcher",
    "OptionsModal",
    "ParagraphReviewModal",
    "highlight_side_by_side_diff",
]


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
            list_view.append(ListItem(Label(f"(No .epub files in {escape_markup(str(directory))})")))
            return
        for epub in self._epubs:
            list_view.append(ListItem(Label(escape_markup(epub.name))))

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

            book_path = Path(raw_book)
            count, _ = inspect_epub(book_path)
            validate_chapter_range(count, initial, final)

            self._state.select_book(book_path)
            self._state.books_dir = books_dir
            self._state.output_dir = output_dir
            self._state.initial = initial
            self._state.final = final
            self._state.no_copy = self.query_one("#no-copy-switch", Switch).value
        except Exception as exc:
            error.update(escape_markup(str(exc)))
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

    def _compose_role_pane(
        self,
        role: str,
        title: str,
        *,
        url: str,
        api_key: str,
        model: str,
        temperature: float | None,
        inherit: bool | None = None,
        inherit_label: str = "",
    ) -> TabPane:
        children: list[Horizontal | Input | Label | Select[str]] = []
        if inherit is not None:
            children.append(
                Horizontal(
                    Switch(value=inherit, id=f"{role}-inherit"),
                    Label(inherit_label, classes="switch-label"),
                    classes="switch-row",
                )
            )
        children.extend(
            [
                Label("Base URL", classes="field-label"),
                Input(value=url, id=f"{role}-url"),
                Label("API Key (masked)", classes="field-label"),
                Horizontal(
                    Input(value=api_key, password=True, id=f"{role}-key"),
                    Button("Fetch models", id=f"{role}-fetch-btn"),
                    classes="row",
                ),
                Label("Model", classes="field-label"),
                Input(value=model, id=f"{role}-model"),
                Select[str](options=[], allow_blank=True, id=f"{role}-model-select"),
                Label("Temperature (0.0-2.0, blank = provider default)", classes="field-label"),
                Input(
                    value="" if temperature is None else str(temperature),
                    id=f"{role}-temp",
                    placeholder="default",
                ),
            ]
        )
        return TabPane(title, *children, id=f"tab-{role}")

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-card"):
            yield Static("Providers, API Keys & Models", classes="modal-title")
            with TabbedContent(id="model-tabs"):
                yield self._compose_role_pane(
                    "editor",
                    "Editor",
                    url=self._state.editor_base_url,
                    api_key=self._state.editor_api_key,
                    model=self._state.editor_model,
                    temperature=self._state.editor_temperature,
                )
                yield self._compose_role_pane(
                    "reviewer",
                    "Reviewer",
                    url=self._state.reviewer_base_url,
                    api_key=self._state.reviewer_api_key,
                    model=self._state.reviewer_model,
                    temperature=self._state.reviewer_temperature,
                    inherit=self._state.reviewer_inherit,
                    inherit_label="Inherit settings from Editor",
                )
                yield self._compose_role_pane(
                    "fidelity",
                    "Fidelity",
                    url=self._state.fidelity_base_url,
                    api_key=self._state.fidelity_api_key,
                    model=self._state.fidelity_model,
                    temperature=self._state.fidelity_temperature,
                    inherit=self._state.fidelity_inherit,
                    inherit_label="Inherit settings from Reviewer",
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
        if not url:
            return
        if not force and not key:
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
            f"Could not fetch models ({escape_markup(error_type)}); enter a model name manually."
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
            parse_temperature(raw_temp, source.capitalize())

            source_models = self._fetched_models.get(source)
            for role in ("editor", "reviewer", "fidelity"):
                self.query_one(f"#{role}-url", Input).value = url
                self.query_one(f"#{role}-key", Input).value = key
                self.query_one(f"#{role}-model", Input).value = model
                self.query_one(f"#{role}-temp", Input).value = raw_temp
                if source_models and model in source_models:
                    self._on_models_fetched(role, source_models)

            self.query_one("#reviewer-inherit", Switch).value = True
            self.query_one("#fidelity-inherit", Switch).value = True
            error.update("")
            self.notify("Applied provider settings to Editor, Reviewer, and Fidelity")
        except Exception as exc:
            error.update(escape_markup(str(exc)))

    def _apply(self, *, persist: bool) -> None:
        error = self.query_one("#model-error", Static)
        try:
            editor_url = self.query_one("#editor-url", Input).value.strip()
            editor_key = self.query_one("#editor-key", Input).value.strip()
            editor_model = self.query_one("#editor-model", Input).value.strip()
            if not editor_url or not editor_model:
                raise ValueError("Editor base URL and model are required")
            editor_temp = parse_temperature(self.query_one("#editor-temp", Input).value, "Editor")

            rev_inherit = self.query_one("#reviewer-inherit", Switch).value
            if rev_inherit:
                rev_url = editor_url
                rev_key = editor_key
                rev_model = editor_model
                rev_temp = editor_temp
            else:
                rev_url = self.query_one("#reviewer-url", Input).value.strip() or editor_url
                rev_key = self.query_one("#reviewer-key", Input).value.strip() or editor_key
                rev_model = self.query_one("#reviewer-model", Input).value.strip() or editor_model
                rev_temp = parse_temperature(self.query_one("#reviewer-temp", Input).value, "Reviewer")

            fid_inherit = self.query_one("#fidelity-inherit", Switch).value
            if fid_inherit:
                fid_url = rev_url
                fid_key = rev_key
                fid_model = rev_model
                fid_temp = rev_temp
            else:
                fid_url = self.query_one("#fidelity-url", Input).value.strip() or rev_url
                fid_key = self.query_one("#fidelity-key", Input).value.strip() or rev_key
                fid_model = self.query_one("#fidelity-model", Input).value.strip() or rev_model
                fid_temp = parse_temperature(self.query_one("#fidelity-temp", Input).value, "Fidelity")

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
            error.update(escape_markup(str(exc)))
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
            yield Label("Mode and language", classes="field-label")
            with Horizontal(classes="row mode-row"):
                yield Select[str](
                    options=[("Correction", "correction"), ("Translation", "translation")],
                    value=self._state.mode,
                    allow_blank=False,
                    id="mode-select",
                )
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
                yield Switch(value=self._state.opinion, id="opinion-switch", disabled=self._state.mode == "translation")
                yield Label("Style review (correction only)", classes="switch-label")
            with Horizontal(classes="switch-row"):
                yield Switch(value=self._state.fidelity, id="fidelity-switch")
                yield Label("Fidelity check (detect omissions & name changes)", classes="switch-label")
            with Horizontal(classes="switch-row"):
                yield Switch(value=self._state.manual_review, id="manual-review-switch")
                yield Label("Manual review (side-by-side paragraph diff before commit)", classes="switch-label")
            with Horizontal(classes="switch-row"):
                yield Switch(value=self._state.bilingual, id="bilingual-switch")
                yield Label("Bilingual output (keep original paragraph below edited)", classes="switch-label")
            with Horizontal(classes="switch-row"):
                yield Switch(value=self._state.update_language, id="update-language-switch")
                yield Label("Update EPUB language metadata (<dc:language>)", classes="switch-label")
            yield Static("", id="options-error", classes="error-text")
            with Horizontal(classes="modal-actions"):
                yield Button("Cancel", id="cancel-btn")
                yield Button("Apply (session)", id="apply-btn")
                yield Button("Save to config", variant="primary", id="save-btn")

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "mode-select":
            self.query_one("#opinion-switch", Switch).disabled = event.value == "translation"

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
            temperature = parse_temperature(self.query_one("#temp-input", Input).value, "Editor")
            workers = int(self.query_one("#workers-input", Input).value.strip())
            if workers < 1:
                raise ValueError("Max workers must be at least 1")

            self._state.mode = validate_mode(cast(str, self.query_one("#mode-select", Select).value))
            self._state.target_language = language
            self._state.edit_intensity = intensity
            self._state.editor_temperature = temperature
            self._state.max_workers = workers
            self._state.opinion = self.query_one("#opinion-switch", Switch).value
            self._state.fidelity = self.query_one("#fidelity-switch", Switch).value
            self._state.manual_review = self.query_one("#manual-review-switch", Switch).value
            self._state.bilingual = self.query_one("#bilingual-switch", Switch).value
            self._state.update_language = self.query_one("#update-language-switch", Switch).value

            if persist:
                self._state.save()
        except Exception as exc:
            error.update(escape_markup(str(exc)))
            return
        self.dismiss(True)
