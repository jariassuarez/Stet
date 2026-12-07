"""Interactive OpenCode/Codex/AGY-style terminal console for Stet."""

import shlex
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from openai import OpenAIError
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.suggester import SuggestFromList
from textual.widgets import DataTable, Footer, Input, ProgressBar, RichLog, Static

from stet.chunking import DEFAULT_CHUNK_OVERLAP
from stet.config import (
    PROVIDER_PRESETS,
    config_path,
    delete_profile,
    list_profiles,
    load_config,
    load_style_guide,
    resolve_provider_preset,
    save_profile,
)
from stet.epub import EpubParser
from stet.glossary import extract_glossary_candidates
from stet.guards import check_paragraph_guards
from stet.llm import OpenAILLMClient, TokenUsage, list_models
from stet.pipeline import BookCorrectionPipeline, ChapterReviewContext, PipelineCancelledError, PipelineEvent
from stet.prompts import validate_intensity, validate_language
from stet.report import RunReport, estimate_book_run, format_run_estimate, write_report
from stet.repository import EpubRepository
from stet.services import CorrectionService, ReviewService
from stet.tui.modals import (
    BookSelectModal,
    DiffPreviewModal,
    ModelConfigModal,
    ModelFetcher,
    OptionsModal,
    ParagraphReviewModal,
)
from stet.tui.state import SessionState, mask_secret

SLASH_COMMANDS = [
    "/book",
    "/model",
    "/options",
    "/language",
    "/intensity",
    "/temp",
    "/workers",
    "/range",
    "/opinion",
    "/fidelity",
    "/glossary",
    "/style",
    "/profile",
    "/preset",
    "/estimate",
    "/report",
    "/diff",
    "/review",
    "/commit",
    "/retry",
    "/test",
    "/run",
    "/cancel",
    "/save",
    "/help",
    "/quit",
]

ClientFactory = Callable[..., Any]


def _stet_version() -> str:
    try:
        return version("stet")
    except PackageNotFoundError:
        return "dev"


class StetApp(App[int]):
    """Interactive terminal console for configuring and running Stet."""

    CSS_PATH = "styles.tcss"
    TITLE = "stet"
    BINDINGS = [
        Binding("ctrl+b", "open_book_modal", "Book", priority=True),
        Binding("ctrl+k", "open_model_modal", "Models", priority=True),
        Binding("ctrl+o", "open_options_modal", "Options", priority=True),
        Binding("ctrl+r", "start_run", "Run", priority=True),
        Binding("ctrl+x", "cancel_run", "Cancel", priority=True),
        Binding("ctrl+q", "quit_app", "Quit", priority=True),
    ]

    def __init__(
        self,
        state: SessionState,
        *,
        client_factory: ClientFactory = OpenAILLMClient,
        model_fetcher: ModelFetcher = list_models,
    ) -> None:
        super().__init__()
        self.state = state
        self._client_factory = client_factory
        self._model_fetcher = model_fetcher
        self._cancel_event: threading.Event | None = None
        self._pipeline_running = False
        self._row_keys: dict[int, str] = {}
        self._last_report: RunReport | None = None
        self._last_book: Any = None
        self._chapter_reviews: dict[int, ChapterReviewContext] = {}
        self._committed_chapters: set[int] = set()
        self._pending_batch: set[int] = set()
        self._batch_continue_event: threading.Event | None = None

    def compose(self) -> ComposeResult:
        yield Static("", id="topbar")
        yield Static("", id="summary")
        with Horizontal(id="workspace"):
            with Vertical(id="chapters-pane"):
                yield Static("Chapters", classes="pane-title")
                yield DataTable(id="chapters", cursor_type="row")
            with Vertical(id="log-pane"):
                yield Static("Console", classes="pane-title")
                yield RichLog(id="log", highlight=False, markup=True, wrap=True)
        with Horizontal(id="progress-row"):
            yield ProgressBar(total=100, show_eta=False, id="progress")
            yield Static("idle", id="metrics")
        with Horizontal(id="command-box"):
            yield Static(">", id="command-prefix")
            yield Input(
                placeholder="Type a /command (/book, /model, /options, /language, /intensity, /temp, /run, /help)...",
                suggester=SuggestFromList(SLASH_COMMANDS, case_sensitive=False),
                id="command-input",
            )
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#chapters", DataTable)
        table.add_column("#", key="idx")
        table.add_column("Chapter", key="chapter")
        table.add_column("Status", key="status")
        table.add_column("Try", key="attempt")
        self._refresh_ui()
        self._write_log(
            f"[bold cyan]stet v{_stet_version()}[/] — interactive EPUB editor & translator\n"
            f"Config: [dim]{config_path()}[/]\n"
            "Type [bold]/help[/] for commands, or use [bold]^B[/] Book · [bold]^K[/] Models · "
            "[bold]^O[/] Options · [bold]^R[/] Run."
        )
        self.query_one("#command-input", Input).focus()

    def _write_log(self, message: str) -> None:
        self.query_one("#log", RichLog).write(message)

    def _refresh_ui(self) -> None:
        temp_label = "default" if self.state.editor_temperature is None else f"{self.state.editor_temperature:g}"
        topbar = (
            f"stet v{_stet_version()}   │   "
            f"model: {self.state.editor_model} ({mask_secret(self.state.editor_api_key)})   │   "
            f"lang: {self.state.target_language}   │   "
            f"intensity: {self.state.edit_intensity}   │   "
            f"temp: {temp_label}"
        )
        self.query_one("#topbar", Static).update(topbar)

        if self.state.book_path is not None:
            stop = self.state.final or self.state.chapter_count
            book_line = (
                f"[bold]Book:[/]     {self.state.book_path} "
                f"({self.state.chapter_count} chapters, range {self.state.initial}..{stop} -> {self.state.output_dir}/)"
            )
        else:
            book_line = "[bold]Book:[/]     [yellow](none selected — press ^B or run /book)[/]"

        rev_url, _, rev_model, _ = self.state.effective_reviewer()
        fid_url, _, fid_model, _ = self.state.effective_fidelity()
        rev_desc = f"on ({rev_model})" if self.state.opinion else "off"
        fid_desc = f"on ({fid_model})" if self.state.fidelity else "off"
        mode_desc = "update (--no-copy)" if self.state.no_copy else "fresh copy"
        manual_suffix = " · [cyan]Manual review: on[/]" if self.state.manual_review else ""
        pipeline_line = (
            f"[bold]Pipeline:[/] Editor [{self.state.editor_base_url}] · "
            f"Review [{rev_desc}] · Fidelity [{fid_desc}] · "
            f"Workers: {self.state.max_workers} · Output: {mode_desc}{manual_suffix}"
        )
        _ = (rev_url, fid_url)
        self.query_one("#summary", Static).update(f"{book_line}\n{pipeline_line}")
        self._populate_chapter_table()

    def _populate_chapter_table(self) -> None:
        if self._pipeline_running:
            return
        table = self.query_one("#chapters", DataTable)
        table.clear()
        self._row_keys.clear()
        if not self.state.chapter_paths:
            return
        stop = self.state.final or self.state.chapter_count
        for idx in range(self.state.initial, min(stop, len(self.state.chapter_paths))):
            key = str(idx)
            self._row_keys[idx] = key
            table.add_row(f"{idx:02d}", Path(self.state.chapter_paths[idx]).name, "ready", "-", key=key)

    def action_open_book_modal(self) -> None:
        if self._pipeline_running:
            self._write_log("[yellow]Cannot change book while a run is in progress.[/]")
            return
        self.push_screen(BookSelectModal(self.state), self._on_modal_closed("Book selection updated."))

    def action_open_model_modal(self) -> None:
        if self._pipeline_running:
            self._write_log("[yellow]Cannot change model settings while a run is in progress.[/]")
            return
        self.push_screen(
            ModelConfigModal(self.state, model_fetcher=self._model_fetcher),
            self._on_modal_closed("Model configuration updated."),
        )

    def action_open_options_modal(self) -> None:
        if self._pipeline_running:
            self._write_log("[yellow]Cannot change options while a run is in progress.[/]")
            return
        self.push_screen(OptionsModal(self.state), self._on_modal_closed("Editing options updated."))

    def _on_modal_closed(self, success_message: str) -> Callable[[bool | None], None]:
        def callback(changed: bool | None) -> None:
            if changed:
                self._refresh_ui()
                self._write_log(f"[green]{success_message}[/]")
            self.query_one("#command-input", Input).focus()

        return callback

    def action_quit_app(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._batch_continue_event is not None:
            self._batch_continue_event.set()
        self.exit(0)

    def action_cancel_run(self) -> None:
        if not self._pipeline_running or self._cancel_event is None:
            self._write_log("[dim]No active run to cancel.[/]")
            return
        self._cancel_event.set()
        if self._batch_continue_event is not None:
            self._batch_continue_event.set()
        self._write_log("[yellow]Cancellation requested — waiting for active requests to stop...[/]")

    def action_start_run(self) -> None:
        if self._pipeline_running:
            self._write_log("[yellow]A run is already in progress.[/]")
            return
        if self.state.book_path is None:
            self._write_log("[red]No book selected. Use /book or ^B first.[/]")
            return
        self._pipeline_running = True
        self._cancel_event = threading.Event()
        self._populate_for_run()
        self._run_pipeline_worker()

    def _test_endpoints(self) -> None:
        targets: list[tuple[list[str], str, str, str]] = []

        def add_target(role: str, url: str, key: str, model: str) -> None:
            for roles, existing_url, existing_key, existing_model in targets:
                if (existing_url, existing_key, existing_model) == (url, key, model):
                    roles.append(role)
                    return
            targets.append(([role], url, key, model))

        add_target("Editor", self.state.editor_base_url, self.state.editor_api_key, self.state.editor_model)
        if self.state.opinion:
            rev_url, rev_key, rev_model, _ = self.state.effective_reviewer()
            add_target("Reviewer", rev_url, rev_key, rev_model)
        if self.state.fidelity:
            fid_url, fid_key, fid_model, _ = self.state.effective_fidelity()
            add_target("Fidelity", fid_url, fid_key, fid_model)

        self._write_log(f"[cyan]Testing {len(targets)} endpoint configuration(s)...[/]")
        self._test_endpoints_worker(targets)

    @work(thread=True)
    def _test_endpoints_worker(self, targets: list[tuple[list[str], str, str, str]]) -> None:
        for roles, url, key, model in targets:
            label = "/".join(roles)
            start = time.perf_counter()
            try:
                models = self._model_fetcher(url, key)
                elapsed = time.perf_counter() - start
                if not models:
                    msg = f"[yellow]![/] {label} ({url}): reachable, but returned no models [{elapsed:.2f}s]"
                elif model in models:
                    msg = (
                        f"[green]✓[/] {label} ({url}): OK — {len(models)} models; '{model}' available [{elapsed:.2f}s]"
                    )
                else:
                    msg = (
                        f"[yellow]![/] {label} ({url}): reachable ({len(models)} models), "
                        f"but '{model}' not listed [{elapsed:.2f}s]"
                    )
            except OpenAIError as exc:
                elapsed = time.perf_counter() - start
                status = getattr(exc, "status_code", "n/a")
                msg = f"[red]✗[/] {label} ({url}): failed ({type(exc).__name__}, HTTP status {status}) [{elapsed:.2f}s]"
            except Exception as exc:
                elapsed = time.perf_counter() - start
                msg = f"[red]✗[/] {label} ({url}): failed ({type(exc).__name__}) [{elapsed:.2f}s]"
            self.call_from_thread(self._write_log, msg)

    def _populate_for_run(self) -> None:
        table = self.query_one("#chapters", DataTable)
        table.clear()
        self._row_keys.clear()
        stop = self.state.final or self.state.chapter_count
        selected = range(self.state.initial, stop)
        for idx in selected:
            key = str(idx)
            self._row_keys[idx] = key
            table.add_row(f"{idx:02d}", Path(self.state.chapter_paths[idx]).name, "queued", "-", key=key)
        progress = self.query_one("#progress", ProgressBar)
        progress.update(total=max(len(selected), 1), progress=0)
        self.query_one("#metrics", Static).update(f"0/{len(selected)} chapters · starting...")
        self._write_log(
            f"[cyan]Starting run:[/] {self.state.book_path} "
            f"(chapters {self.state.initial}..{stop}, lang={self.state.target_language}, "
            f"intensity={self.state.edit_intensity})"
        )

    @work(thread=True, exclusive=True)
    def _run_pipeline_worker(self) -> None:
        assert self.state.book_path is not None
        assert self._cancel_event is not None
        try:
            book = EpubParser().parse(str(self.state.book_path))
            BookCorrectionPipeline.chapter_range(book, self.state.initial, self.state.final)
            self._last_book = book
            self._chapter_reviews.clear()
            self._committed_chapters.clear()
            self._pending_batch.clear()
            self._batch_continue_event = None
            repository = EpubRepository()
            destination = repository.output_path(book, self.state.output_dir)
            if self.state.no_copy and not destination.is_file():
                raise FileNotFoundError(f"Output EPUB not found: {destination}")

            rev_url, rev_key, rev_model, rev_temp = self.state.effective_reviewer()
            fid_url, fid_key, fid_model, fid_temp = self.state.effective_fidelity()

            with ExitStack() as stack:
                style_guide = self.state.style_guide or None
                editor = stack.enter_context(
                    self._client_factory(
                        self.state.editor_base_url,
                        self.state.editor_api_key,
                        self.state.editor_model,
                        temperature=self.state.editor_temperature,
                        language=self.state.target_language,
                        intensity=self.state.edit_intensity,
                        glossary=self.state.glossary or None,
                        style_guide=style_guide,
                    )
                )
                reviewer = editor
                fidelity = editor
                if self.state.opinion:
                    reviewer = stack.enter_context(
                        self._client_factory(
                            rev_url,
                            rev_key,
                            rev_model,
                            temperature=rev_temp,
                            language=self.state.target_language,
                            intensity=self.state.edit_intensity,
                            glossary=self.state.glossary or None,
                            style_guide=style_guide,
                        )
                    )
                if self.state.fidelity:
                    fidelity = stack.enter_context(
                        self._client_factory(
                            fid_url,
                            fid_key,
                            fid_model,
                            temperature=fid_temp,
                            language=self.state.target_language,
                            intensity=self.state.edit_intensity,
                            glossary=self.state.glossary or None,
                            style_guide=style_guide,
                        )
                    )
                chunk_limit = self.state.max_chunk_tokens or None
                pipeline = BookCorrectionPipeline(
                    CorrectionService(editor, max_chunk_tokens=chunk_limit, chunk_overlap=DEFAULT_CHUNK_OVERLAP),
                    ReviewService(reviewer, fidelity, randomize_order=True, max_chunk_tokens=chunk_limit),
                    repository,
                    max_workers=self.state.max_workers,
                    opinion=self.state.opinion,
                    fidelity=self.state.fidelity,
                    output_dir=self.state.output_dir,
                    fresh_copy=not self.state.no_copy,
                    intensity=self.state.edit_intensity,
                    enable_guards=True,
                    glossary=self.state.glossary or None,
                    resume=not self.state.manual_review,
                    defer_save=self.state.manual_review,
                    on_event=lambda evt: self.call_from_thread(self._handle_pipeline_event, evt),
                    on_chapter_ready=lambda ctx: self.call_from_thread(self._store_chapter_review, ctx),
                    on_batch_wait=self._wait_for_batch_commit if self.state.manual_review else None,
                    cancel_event=self._cancel_event,
                )
                pipeline.run(book, self.state.initial, self.state.final)
                self._last_book = book
                for idx, ctx in pipeline.chapter_reviews.items():
                    self._chapter_reviews[idx] = ctx
                clients = [editor]
                if reviewer is not editor:
                    clients.append(reviewer)
                if fidelity is not editor and fidelity is not reviewer:
                    clients.append(fidelity)
                usage = TokenUsage.combine(
                    client.usage_snapshot() for client in clients if hasattr(client, "usage_snapshot")
                )
                if pipeline.last_report is not None:
                    self._last_report = pipeline.last_report.with_usage(usage)
            usage_suffix = (
                f" ({usage.total_tokens:,} tokens across {usage.requests:,} request(s))"
                if (usage.total_tokens or usage.requests)
                else ""
            )
            if self.state.manual_review:
                self.call_from_thread(
                    self._on_run_finished,
                    f"[bold cyan]Manual review ready[/]{usage_suffix} — double-click any chapter (or press Enter) "
                    "to inspect side-by-side diffs & verdicts, or run [bold]/commit[/] to save all.",
                )
            else:
                self.call_from_thread(
                    self._on_run_finished,
                    f"[bold green]Saved {destination}[/]{usage_suffix} "
                    "[dim](double-click any chapter to inspect diffs & verdicts)[/]",
                )
        except PipelineCancelledError:
            self.call_from_thread(self._on_run_finished, "[yellow]Run cancelled. Existing output left intact.[/]")
        except OpenAIError as exc:
            status = getattr(exc, "status_code", "n/a")
            self.call_from_thread(
                self._on_run_finished,
                f"[bold red]Model request failed ({type(exc).__name__}, HTTP status {status})[/]",
            )
        except Exception as exc:
            self.call_from_thread(self._on_run_finished, f"[bold red]Error: {exc}[/]")

    def _handle_pipeline_event(self, event: PipelineEvent) -> None:
        table = self.query_one("#chapters", DataTable)
        if event.chapter_index is not None and event.chapter_index in self._row_keys:
            row_key = self._row_keys[event.chapter_index]
            stage_labels = {
                "editing": "editing...",
                "reviewing": "reviewing...",
                "fidelity": "fidelity...",
                "re_editing": f"re-editing ({event.attempt}/3)...",
                "accepted": "accepted",
                "kept_original": "kept original",
                "skipped": "skipped",
            }
            label = stage_labels.get(event.stage, event.stage)
            table.update_cell(row_key, "status", label)
            table.update_cell(row_key, "attempt", str(event.attempt) if event.attempt else "-")
        if event.stage in ("accepted", "kept_original", "skipped"):
            self.query_one("#progress", ProgressBar).update(progress=event.completed)
            self.query_one("#metrics", Static).update(
                f"{event.completed}/{event.total} chapters · {event.elapsed:.1f}s · {event.tokens_per_sec:.0f} tok/s"
            )
        elif event.stage == "saving":
            self.query_one("#metrics", Static).update("writing EPUB...")
        elif event.stage == "saved":
            self.query_one("#metrics", Static).update(f"done ({event.elapsed:.1f}s)")
        elif event.stage == "cancelled":
            self.query_one("#metrics", Static).update("cancelled")

    def _on_run_finished(self, summary: str) -> None:
        self._pipeline_running = False
        self._cancel_event = None
        self._pending_batch.clear()
        self._batch_continue_event = None
        self._write_log(summary)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "command-input":
            return
        raw = event.value.strip()
        event.input.value = ""
        if not raw:
            return
        self.handle_command(raw)

    def handle_command(self, raw: str) -> None:
        """Parse and execute a slash command from the console prompt."""
        try:
            parts = shlex.split(raw)
        except ValueError as exc:
            self._write_log(f"[red]Invalid command syntax: {exc}[/]")
            return
        if not parts:
            return
        cmd = parts[0].lower()
        args = parts[1:]

        try:
            if cmd in ("/quit", "/exit"):
                self.action_quit_app()
            elif cmd == "/help":
                self._write_log(
                    "[bold]Commands:[/]\n"
                    "  [cyan]/book[/] [path]           Open book picker or select an EPUB\n"
                    "  [cyan]/model[/] [name]          Open provider/API key modal or set editor model\n"
                    "  [cyan]/options[/]               Open editing & translation options modal\n"
                    "  [cyan]/language[/] <lang>       Set target language (e.g. English, Spanish)\n"
                    "  [cyan]/intensity[/] <level>     Set edit intensity: light, balanced, deep\n"
                    "  [cyan]/temp[/] <0-2|default>    Set editor temperature\n"
                    "  [cyan]/workers[/] <N>           Set max parallel chapters\n"
                    "  [cyan]/range[/] <start> [end]   Set chapter range (0-based)\n"
                    "  [cyan]/opinion[/] <on|off>      Toggle style review\n"
                    "  [cyan]/fidelity[/] <on|off>     Toggle fidelity check\n"
                    "  [cyan]/glossary[/] [add|rm|scan|clear] Manage locked book glossary terms\n"
                    "  [cyan]/style[/] [text|file <path>|clear] Set custom editing/translation style rules\n"
                    "  [cyan]/profile[/] [list|use|save|rm] Manage named configuration profiles\n"
                    "  [cyan]/preset[/] [list|<name>]  Apply a built-in provider preset (ollama, openai, ...)\n"
                    "  [cyan]/estimate[/]              Estimate chunks, tokens, and requests (dry run)\n"
                    "  [cyan]/report[/] [path]         Show last run summary or export to Markdown/JSON\n"
                    "  [cyan]/diff[/] [chapter]        Preview before/after edits for one chapter\n"
                    "  [cyan]/review[/] [on|off|N]     Toggle manual side-by-side review or review chapter N\n"
                    "  [cyan]/commit[/]                Commit all reviewed chapters to the output EPUB\n"
                    "  [cyan]/retry[/] <chapter> [note] Re-edit one chapter with optional custom feedback\n"
                    "  [cyan]/test[/]                  Test configured endpoint(s) & API key(s)\n"
                    "  [cyan]/save[/]                  Save settings to ~/.config/stet/config.json\n"
                    "  [cyan]/run[/]                   Start processing the selected book\n"
                    "  [cyan]/cancel[/]                Cancel an active run\n"
                    "  [cyan]/quit[/]                  Exit Stet"
                )
            elif cmd == "/book":
                if not args:
                    self.action_open_book_modal()
                else:
                    self.state.select_book(Path(" ".join(args)))
                    self._refresh_ui()
                    self._write_log(f"[green]Selected[/] {self.state.book_path} ({self.state.chapter_count} chapters)")
            elif cmd == "/model":
                if not args:
                    self.action_open_model_modal()
                else:
                    self.state.editor_model = " ".join(args)
                    self._refresh_ui()
                    self._write_log(f"[green]Editor model set to[/] {self.state.editor_model}")
            elif cmd == "/options":
                self.action_open_options_modal()
            elif cmd == "/language":
                if not args:
                    self._write_log(f"Target language: [bold]{self.state.target_language}[/]")
                else:
                    self.state.target_language = validate_language(" ".join(args))
                    self._refresh_ui()
                    self._write_log(f"[green]Target language set to[/] {self.state.target_language}")
            elif cmd == "/intensity":
                if not args:
                    self._write_log(f"Edit intensity: [bold]{self.state.edit_intensity}[/]")
                else:
                    self.state.edit_intensity = validate_intensity(args[0])
                    self._refresh_ui()
                    self._write_log(f"[green]Edit intensity set to[/] {self.state.edit_intensity}")
            elif cmd == "/temp":
                if not args:
                    cur = "default" if self.state.editor_temperature is None else str(self.state.editor_temperature)
                    self._write_log(f"Editor temperature: [bold]{cur}[/]")
                elif args[0].lower() in ("default", "none", "unset"):
                    self.state.editor_temperature = None
                    self._refresh_ui()
                    self._write_log("[green]Editor temperature reset to provider default[/]")
                else:
                    val = float(args[0])
                    if not (0.0 <= val <= 2.0):
                        raise ValueError("Temperature must be between 0.0 and 2.0")
                    self.state.editor_temperature = val
                    self._refresh_ui()
                    self._write_log(f"[green]Editor temperature set to[/] {val:g}")
            elif cmd == "/workers":
                if not args:
                    self._write_log(f"Max workers: [bold]{self.state.max_workers}[/]")
                else:
                    workers = int(args[0])
                    if workers < 1:
                        raise ValueError("Max workers must be at least 1")
                    self.state.max_workers = workers
                    self._refresh_ui()
                    self._write_log(f"[green]Max workers set to[/] {workers}")
            elif cmd == "/range":
                if not args:
                    self._write_log(f"Range: {self.state.initial}..{self.state.final or 'end'}")
                else:
                    initial = int(args[0])
                    final = int(args[1]) if len(args) > 1 else 0
                    if initial < 0 or final < 0 or (final and final < initial):
                        raise ValueError("Invalid chapter range")
                    self.state.initial = initial
                    self.state.final = final
                    self._refresh_ui()
                    self._write_log(f"[green]Chapter range set to[/] {initial}..{final or 'end'}")
            elif cmd == "/opinion":
                if not args:
                    self._write_log(f"Style review: {'on' if self.state.opinion else 'off'}")
                else:
                    self.state.opinion = args[0].lower() in ("on", "true", "1", "yes")
                    self._refresh_ui()
                    self._write_log(f"[green]Style review:[/] {'on' if self.state.opinion else 'off'}")
            elif cmd == "/fidelity":
                if not args:
                    self._write_log(f"Fidelity check: {'on' if self.state.fidelity else 'off'}")
                else:
                    self.state.fidelity = args[0].lower() in ("on", "true", "1", "yes")
                    self._refresh_ui()
                    self._write_log(f"[green]Fidelity check:[/] {'on' if self.state.fidelity else 'off'}")
            elif cmd == "/glossary":
                self._handle_glossary_command(args)
            elif cmd == "/style":
                self._handle_style_command(args)
            elif cmd == "/profile":
                self._handle_profile_command(args)
            elif cmd == "/preset":
                self._handle_preset_command(args)
            elif cmd == "/estimate":
                self._handle_estimate_command()
            elif cmd == "/report":
                self._handle_report_command(args)
            elif cmd == "/diff":
                self._start_diff_preview(args)
            elif cmd == "/review":
                self._handle_review_command(args)
            elif cmd == "/commit":
                self._handle_commit_command()
            elif cmd == "/retry":
                self._start_chapter_retry(args)
            elif cmd == "/save":
                saved = self.state.save()
                self._write_log(f"[green]Saved configuration to[/] {saved}")
            elif cmd == "/test":
                self._test_endpoints()
            elif cmd == "/run":
                self.action_start_run()
            elif cmd == "/cancel":
                self.action_cancel_run()
            else:
                self._write_log(f"[yellow]Unknown command:[/] {cmd}. Type [bold]/help[/] for available commands.")
        except Exception as exc:
            self._write_log(f"[red]{exc}[/]")

    def _handle_glossary_command(self, args: list[str]) -> None:
        if not args:
            if not self.state.glossary:
                self._write_log("[dim]Glossary is empty. Use /glossary add Source=Target or /glossary scan.[/]")
                return
            lines = [f"  {src} -> {dst}" for src, dst in sorted(self.state.glossary.items())]
            self._write_log("[bold]Glossary:[/]\n" + "\n".join(lines))
            return

        action = args[0].lower()
        rest = args[1:]
        if action == "add" and rest:
            spec = " ".join(rest)
            if "=" in spec:
                src, dst = spec.split("=", 1)
            else:
                src = dst = spec
            src, dst = src.strip(), dst.strip()
            if not src or not dst:
                raise ValueError("Usage: /glossary add Source=Target")
            self.state.glossary[src] = dst
            self.state.save_book_glossary()
            self._write_log(f"[green]Glossary added:[/] {src} -> {dst}")
        elif action in ("rm", "remove", "del") and rest:
            key = " ".join(rest).strip()
            if key not in self.state.glossary:
                self._write_log(f"[yellow]Term not in glossary:[/] {key}")
                return
            del self.state.glossary[key]
            self.state.save_book_glossary()
            self._write_log(f"[green]Removed from glossary:[/] {key}")
        elif action == "clear":
            self.state.glossary.clear()
            self.state.save_book_glossary()
            self._write_log("[green]Glossary cleared.[/]")
        elif action == "scan":
            if self.state.book_path is None:
                self._write_log("[red]Select a book first (/book).[/]")
                return
            if "--ai" in rest:
                self._write_log("[cyan]Scanning book excerpt with AI for glossary terms...[/]")
                self._ai_glossary_scan_worker()
                return
            book = EpubParser().parse(str(self.state.book_path))
            all_paragraphs = [p for ch in book.chapters for p in ch.paragraphs]
            candidates = extract_glossary_candidates(all_paragraphs, min_count=2, limit=25)
            if not candidates:
                self._write_log("[dim]No recurring proper-noun candidates found.[/]")
            else:
                self._write_log("[bold]Glossary candidates:[/] " + ", ".join(candidates))
        else:
            self._write_log("Usage: /glossary [add Source=Target | rm Source | scan [--ai] | clear]")

    @work(thread=True)
    def _ai_glossary_scan_worker(self) -> None:
        assert self.state.book_path is not None
        try:
            book = EpubParser().parse(str(self.state.book_path))
            sample_parts: list[str] = []
            char_budget = 12_000
            used = 0
            for ch in book.chapters:
                for para in ch.paragraphs:
                    if used + len(para) > char_budget and sample_parts:
                        break
                    sample_parts.append(para)
                    used += len(para)
                if used >= char_budget:
                    break
            if not sample_parts:
                self.call_from_thread(self._write_log, "[dim]No text found to scan.[/]")
                return
            with self._client_factory(
                self.state.editor_base_url,
                self.state.editor_api_key,
                self.state.editor_model,
                temperature=self.state.editor_temperature,
                language=self.state.target_language,
                intensity=self.state.edit_intensity,
            ) as client:
                proposed = client.extract_glossary("\n\n".join(sample_parts))
            added: list[str] = []
            for src, dst in proposed.items():
                if src not in self.state.glossary:
                    self.state.glossary[src] = dst
                    added.append(f"{src} -> {dst}")
            if added:
                self.state.save_book_glossary()
                self.call_from_thread(self._write_log, "[green]AI glossary added:[/] " + ", ".join(added))
            else:
                self.call_from_thread(self._write_log, "[dim]AI scan found no new glossary terms.[/]")
        except OpenAIError as exc:
            status = getattr(exc, "status_code", "n/a")
            self.call_from_thread(
                self._write_log,
                f"[bold red]AI glossary scan failed ({type(exc).__name__}, HTTP status {status})[/]",
            )
        except Exception as exc:
            self.call_from_thread(self._write_log, f"[bold red]AI glossary scan error: {exc}[/]")

    def _handle_style_command(self, args: list[str]) -> None:
        if not args:
            if not self.state.style_guide:
                self._write_log("[dim]No style guide set. Use /style <rules>, /style file <path>, or /style clear.[/]")
            else:
                self._write_log(f"[bold]Style guide:[/]\n{self.state.style_guide}")
            return
        action = args[0].lower()
        if action == "clear":
            self.state.style_guide = ""
            self._write_log("[green]Style guide cleared.[/]")
        elif action == "file" and len(args) >= 2:
            path = Path(" ".join(args[1:]))
            self.state.style_guide = load_style_guide(path)
            self._write_log(f"[green]Loaded style guide from[/] {path}")
        else:
            self.state.style_guide = " ".join(args).strip()
            self._write_log("[green]Style guide updated.[/]")

    def _handle_profile_command(self, args: list[str]) -> None:
        if not args or args[0].lower() == "list":
            names = list_profiles()
            if not names:
                self._write_log("[dim]No saved profiles. Use /profile save <name> to create one.[/]")
            else:
                self._write_log("[bold]Profiles:[/] " + ", ".join(names))
            return
        action = args[0].lower()
        name = " ".join(args[1:]).strip()
        if action == "save" and name:
            save_profile(name, self.state.to_stored_dict())
            self._write_log(f"[green]Saved profile[/] {name}")
        elif action == "use" and name:
            cfg = load_config(profile=name)
            self.state = SessionState.from_config(
                cfg,
                input_path=self.state.book_path,
                output_dir=Path(self.state.output_dir),
                initial=self.state.initial,
                final=self.state.final,
                no_copy=self.state.no_copy,
            )
            self._refresh_ui()
            self._write_log(f"[green]Loaded profile[/] {name}")
        elif action in ("rm", "delete", "del") and name:
            if delete_profile(name):
                self._write_log(f"[green]Deleted profile[/] {name}")
            else:
                self._write_log(f"[yellow]Profile not found:[/] {name}")
        else:
            self._write_log("Usage: /profile [list | use <name> | save <name> | rm <name>]")

    def _handle_preset_command(self, args: list[str]) -> None:
        if not args or args[0].lower() == "list":
            lines = [f"  [cyan]{p.name}[/] — {p.base_url} ({p.description})" for p in PROVIDER_PRESETS.values()]
            self._write_log("[bold]Provider presets:[/]\n" + "\n".join(lines))
            return
        preset = resolve_provider_preset(args[0])
        self.state.editor_base_url = preset.base_url
        if preset.default_api_key:
            self.state.editor_api_key = preset.default_api_key
        if preset.default_model:
            self.state.editor_model = preset.default_model
        self._refresh_ui()
        note = " Set your API key with ^K (/model)." if not preset.default_api_key else ""
        self._write_log(
            f"[green]Applied preset {preset.name}[/] ({preset.base_url}, model {preset.default_model}).{note}"
        )

    def _handle_estimate_command(self) -> None:
        if self.state.book_path is None:
            self._write_log("[red]No book selected. Use /book or ^B first.[/]")
            return
        book = EpubParser().parse(str(self.state.book_path))
        estimate = estimate_book_run(
            book,
            self.state.initial,
            self.state.final,
            max_chunk_tokens=self.state.max_chunk_tokens or None,
            opinion=self.state.opinion,
            fidelity=self.state.fidelity,
        )
        self._write_log(f"[cyan]{format_run_estimate(estimate)}[/]")

    def _handle_report_command(self, args: list[str]) -> None:
        if self._last_report is None:
            self._write_log("[dim]No completed run yet. Run /run first.[/]")
            return
        if args:
            target = Path(" ".join(args))
            saved = write_report(self._last_report, target)
            self._write_log(f"[green]Saved run report to[/] {saved}")
            return
        rep = self._last_report
        self._write_log(
            f"[bold]Last run ({rep.book_name}):[/] "
            f"{rep.accepted_count} accepted, {rep.kept_original_count} kept original, "
            f"{rep.skipped_count} skipped in {rep.elapsed_seconds:.1f}s "
            f"({rep.usage.total_tokens:,} tokens / {rep.usage.requests:,} requests)."
        )

    def _start_diff_preview(self, args: list[str]) -> None:
        if self._pipeline_running:
            self._write_log("[yellow]Cannot preview diff while a run is in progress.[/]")
            return
        if self.state.book_path is None:
            self._write_log("[red]No book selected. Use /book or ^B first.[/]")
            return
        index = int(args[0]) if args else self.state.initial
        if not (0 <= index < self.state.chapter_count):
            raise ValueError(f"Chapter index must be between 0 and {self.state.chapter_count - 1}")
        self._write_log(f"[cyan]Generating diff preview for chapter {index:02d}...[/]")
        self._diff_preview_worker(index)

    def _start_chapter_retry(self, args: list[str]) -> None:
        if self._pipeline_running:
            self._write_log("[yellow]Cannot retry a chapter while a run is in progress.[/]")
            return
        if self.state.book_path is None:
            self._write_log("[red]No book selected. Use /book or ^B first.[/]")
            return
        if not args:
            self._write_log("Usage: /retry <chapter_index> [custom feedback]")
            return
        index = int(args[0])
        if not (0 <= index < self.state.chapter_count):
            raise ValueError(f"Chapter index must be between 0 and {self.state.chapter_count - 1}")
        feedback = " ".join(args[1:]).strip()
        self._write_log(f"[cyan]Retrying chapter {index:02d}...[/]")
        self._retry_chapter_worker(index, feedback)

    @work(thread=True)
    def _retry_chapter_worker(self, index: int, feedback: str) -> None:
        assert self.state.book_path is not None
        try:
            book = EpubParser().parse(str(self.state.book_path))
            chapter = book.chapters[index]
            with self._client_factory(
                self.state.editor_base_url,
                self.state.editor_api_key,
                self.state.editor_model,
                temperature=self.state.editor_temperature,
                language=self.state.target_language,
                intensity=self.state.edit_intensity,
                glossary=self.state.glossary or None,
                style_guide=self.state.style_guide or None,
            ) as editor:
                service = CorrectionService(
                    editor,
                    max_chunk_tokens=self.state.max_chunk_tokens or None,
                    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                )
                if feedback:
                    service.correct_with_feedback(chapter, feedback)
                else:
                    service.correct(chapter)
            if len(chapter.corrected) != len(chapter.paragraphs):
                self.call_from_thread(
                    self._write_log,
                    f"[yellow]Retry for chapter {index:02d} returned {len(chapter.corrected)}/{len(chapter.paragraphs)} "
                    "paragraphs; output not updated.[/]",
                )
                return
            repo = EpubRepository()
            dest = repo.output_path(book, self.state.output_dir)
            repo.replace_chapters(book, [index], self.state.output_dir, fresh_copy=not dest.is_file())
            self.call_from_thread(self._write_log, f"[bold green]Updated chapter {index:02d} in {dest}[/]")
        except OpenAIError as exc:
            status = getattr(exc, "status_code", "n/a")
            self.call_from_thread(
                self._write_log,
                f"[bold red]Chapter retry failed ({type(exc).__name__}, HTTP status {status})[/]",
            )
        except Exception as exc:
            self.call_from_thread(self._write_log, f"[bold red]Chapter retry error: {exc}[/]")

    @work(thread=True)
    def _diff_preview_worker(self, index: int) -> None:
        assert self.state.book_path is not None
        try:
            book = EpubParser().parse(str(self.state.book_path))
            chapter = book.chapters[index]
            with self._client_factory(
                self.state.editor_base_url,
                self.state.editor_api_key,
                self.state.editor_model,
                temperature=self.state.editor_temperature,
                language=self.state.target_language,
                intensity=self.state.edit_intensity,
                glossary=self.state.glossary or None,
                style_guide=self.state.style_guide or None,
            ) as editor:
                service = CorrectionService(
                    editor,
                    max_chunk_tokens=self.state.max_chunk_tokens or None,
                    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                )
                service.correct(chapter)
            guard_note = check_paragraph_guards(
                chapter.paragraphs,
                chapter.corrected,
                intensity=self.state.edit_intensity,
                glossary=self.state.glossary or None,
            )
            self.call_from_thread(
                self._open_diff_modal,
                index,
                Path(chapter.source_path).name,
                list(chapter.paragraphs),
                list(chapter.corrected),
                guard_note,
            )
        except OpenAIError as exc:
            status = getattr(exc, "status_code", "n/a")
            self.call_from_thread(
                self._write_log,
                f"[bold red]Diff preview failed ({type(exc).__name__}, HTTP status {status})[/]",
            )
        except Exception as exc:
            self.call_from_thread(self._write_log, f"[bold red]Diff preview error: {exc}[/]")

    def _open_diff_modal(
        self,
        chapter_index: int,
        chapter_name: str,
        originals: list[str],
        edited: list[str],
        guard_note: str | None,
    ) -> None:
        self.push_screen(
            DiffPreviewModal(
                chapter_index=chapter_index,
                chapter_name=chapter_name,
                originals=originals,
                edited=edited,
                guard_note=guard_note,
            )
        )

    def _store_chapter_review(self, ctx: ChapterReviewContext) -> None:
        self._chapter_reviews[ctx.chapter_index] = ctx

    def _begin_batch_pause(self, batch_indices: list[int], event: threading.Event) -> None:
        self._pending_batch = {idx for idx in batch_indices if idx not in self._committed_chapters}
        self._batch_continue_event = event
        if not self._pending_batch:
            event.set()
            return
        listed = ", ".join(f"{idx:02d}" for idx in sorted(self._pending_batch))
        self.query_one("#metrics", Static).update("paused — double-click chapter to review")
        self._write_log(
            f"[bold cyan]Paused for review[/] (chapter(s) {listed}). "
            "Double-click each chapter to inspect diffs & commit, or run [bold]/commit[/] to continue."
        )

    def _wait_for_batch_commit(self, batch_indices: list[int]) -> bool:
        event = threading.Event()
        self.call_from_thread(self._begin_batch_pause, batch_indices, event)
        while not event.wait(timeout=0.1):
            if self._cancel_event is not None and self._cancel_event.is_set():
                return False
        return not (self._cancel_event is not None and self._cancel_event.is_set())

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id != "chapters":
            return
        raw_key = event.row_key.value
        if not isinstance(raw_key, str) or not raw_key.isdigit():
            return
        index = int(raw_key)
        ctx = self._chapter_reviews.get(index)
        if ctx is not None and self._last_book is not None:
            self._open_single_chapter_review_modal(self._last_book, index, ctx)
            return
        if not self._pipeline_running and self.state.book_path is not None:
            self._write_log(f"[cyan]Running edit & checks for manual review of chapter {index:02d}...[/]")
            self._single_chapter_review_worker(index)
            return
        self._write_log(f"[dim]Chapter {index:02d} is still in progress or queued.[/]")

    def _handle_commit_command(self) -> None:
        if self._pipeline_running and not self._pending_batch:
            self._write_log("[yellow]Cannot commit while chapters are actively editing.[/]")
            return
        if self._last_book is None or not self._chapter_reviews:
            self._write_log("[dim]No reviewed chapters to commit. Run /run first.[/]")
            return
        indices = sorted(self._pending_batch) if self._pending_batch else sorted(self._chapter_reviews)
        repo = EpubRepository()
        dest = repo.output_path(self._last_book, self.state.output_dir)
        fresh = (not self.state.no_copy) and (not dest.is_file())
        repo.replace_chapters(self._last_book, indices, self.state.output_dir, fresh_copy=fresh)
        table = self.query_one("#chapters", DataTable)
        for idx in indices:
            self._committed_chapters.add(idx)
            self._pending_batch.discard(idx)
            if idx in self._row_keys:
                table.update_cell(self._row_keys[idx], "status", "committed")
        self._write_log(f"[bold green]Committed {len(indices)} chapter(s) to {dest}[/]")
        if self._batch_continue_event is not None and not self._pending_batch:
            self._batch_continue_event.set()

    def _handle_review_command(self, args: list[str]) -> None:
        if not args:
            self._write_log(f"Manual review before commit: [bold]{'on' if self.state.manual_review else 'off'}[/]")
            return
        token = args[0].lower()
        if token in ("on", "true", "yes"):
            self.state.manual_review = True
            self._refresh_ui()
            self._write_log("[green]Manual review mode enabled.[/] /run will show side-by-side diffs before commit.")
            return
        if token in ("off", "false", "no"):
            self.state.manual_review = False
            self._refresh_ui()
            self._write_log("[green]Manual review mode disabled.[/]")
            return
        if self._pipeline_running:
            self._write_log("[yellow]Cannot start single-chapter review while a run is in progress.[/]")
            return
        if self.state.book_path is None:
            self._write_log("[red]No book selected. Use /book or ^B first.[/]")
            return
        index = int(args[0])
        if not (0 <= index < self.state.chapter_count):
            raise ValueError(f"Chapter index must be between 0 and {self.state.chapter_count - 1}")
        self._write_log(f"[cyan]Running edit & checks for manual review of chapter {index:02d}...[/]")
        self._single_chapter_review_worker(index)

    @work(thread=True)
    def _single_chapter_review_worker(self, index: int) -> None:
        assert self.state.book_path is not None
        try:
            book = EpubParser().parse(str(self.state.book_path))
            chapter = book.chapters[index]
            rev_url, rev_key, rev_model, rev_temp = self.state.effective_reviewer()
            fid_url, fid_key, fid_model, fid_temp = self.state.effective_fidelity()
            style_guide = self.state.style_guide or None
            chunk_limit = self.state.max_chunk_tokens or None
            with ExitStack() as stack:
                editor = stack.enter_context(
                    self._client_factory(
                        self.state.editor_base_url,
                        self.state.editor_api_key,
                        self.state.editor_model,
                        temperature=self.state.editor_temperature,
                        language=self.state.target_language,
                        intensity=self.state.edit_intensity,
                        glossary=self.state.glossary or None,
                        style_guide=style_guide,
                    )
                )
                reviewer = editor
                fidelity_client = editor
                if self.state.opinion:
                    reviewer = stack.enter_context(
                        self._client_factory(
                            rev_url,
                            rev_key,
                            rev_model,
                            temperature=rev_temp,
                            language=self.state.target_language,
                            intensity=self.state.edit_intensity,
                            glossary=self.state.glossary or None,
                            style_guide=style_guide,
                        )
                    )
                if self.state.fidelity:
                    fidelity_client = stack.enter_context(
                        self._client_factory(
                            fid_url,
                            fid_key,
                            fid_model,
                            temperature=fid_temp,
                            language=self.state.target_language,
                            intensity=self.state.edit_intensity,
                            glossary=self.state.glossary or None,
                            style_guide=style_guide,
                        )
                    )
                correction_svc = CorrectionService(
                    editor, max_chunk_tokens=chunk_limit, chunk_overlap=DEFAULT_CHUNK_OVERLAP
                )
                review_svc = ReviewService(
                    reviewer, fidelity_client, randomize_order=True, max_chunk_tokens=chunk_limit
                )
                correction_svc.correct(chapter)
                guard_note = check_paragraph_guards(
                    chapter.paragraphs,
                    chapter.corrected,
                    intensity=self.state.edit_intensity,
                    glossary=self.state.glossary or None,
                )
                aligned = (
                    tuple(chapter.corrected)
                    if len(chapter.corrected) == len(chapter.paragraphs)
                    else tuple(chapter.paragraphs)
                )
                review_verdict = (
                    review_svc.review(chapter)
                    if self.state.opinion and len(chapter.corrected) == len(chapter.paragraphs)
                    else None
                )
                fidelity_check = (
                    review_svc.check_fidelity(chapter)
                    if self.state.fidelity and len(chapter.corrected) == len(chapter.paragraphs)
                    else None
                )

            auto_rejected = (
                guard_note is not None
                or (review_verdict is not None and review_verdict.better == "TEXT_A")
                or (fidelity_check is not None and fidelity_check.has_issues)
            )
            ctx = ChapterReviewContext(
                chapter_index=index,
                source_path=chapter.source_path,
                originals=tuple(chapter.paragraphs),
                edited=aligned,
                guard_note=guard_note,
                review_verdict=review_verdict,
                fidelity_check=fidelity_check,
                auto_outcome="kept_original" if auto_rejected else "accepted",
            )
            self.call_from_thread(self._open_single_chapter_review_modal, book, index, ctx)
        except OpenAIError as exc:
            status = getattr(exc, "status_code", "n/a")
            self.call_from_thread(
                self._write_log,
                f"[bold red]Manual review failed ({type(exc).__name__}, HTTP status {status})[/]",
            )
        except Exception as exc:
            self.call_from_thread(self._write_log, f"[bold red]Manual review error: {exc}[/]")

    def _open_single_chapter_review_modal(self, book: Any, index: int, ctx: ChapterReviewContext) -> None:
        self._last_book = book
        self._chapter_reviews[index] = ctx

        def on_close(decision: list[str] | None) -> None:
            if decision is None:
                return
            chapter = book.chapters[index]
            chapter.corrected = [] if decision == chapter.paragraphs else list(decision)
            repo = EpubRepository()
            dest = repo.output_path(book, self.state.output_dir)
            repo.replace_chapters(book, [index], self.state.output_dir, fresh_copy=not dest.is_file())
            self._committed_chapters.add(index)
            self._pending_batch.discard(index)
            table = self.query_one("#chapters", DataTable)
            if index in self._row_keys:
                table.update_cell(self._row_keys[index], "status", "committed")
            self._write_log(f"[bold green]Committed reviewed chapter {index:02d} to {dest}[/]")
            if self._batch_continue_event is not None and not self._pending_batch:
                self._batch_continue_event.set()

        self.push_screen(ParagraphReviewModal(ctx), on_close)
