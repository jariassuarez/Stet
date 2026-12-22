"""Interactive OpenCode/Codex/AGY-style terminal console for Stet."""

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from queue import SimpleQueue
from typing import Literal

from openai import OpenAIError
from rich.markup import escape as escape_markup
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.suggester import SuggestFromList
from textual.widgets import DataTable, Footer, Input, ProgressBar, RichLog, Static

from stet.checkpoint import CheckpointStore, checkpoint_path, file_sha256, settings_fingerprint
from stet.chunking import DEFAULT_CHUNK_OVERLAP
from stet.config import config_path
from stet.domain import Book, Chapter
from stet.epub import EpubParser
from stet.glossary import LearnedGlossary
from stet.guards import check_paragraph_guards
from stet.llm import OpenAILLMClient, list_models
from stet.pipeline import BookCorrectionPipeline, ChapterReviewContext, PipelineCancelledError, PipelineEvent
from stet.report import DecisionLog, RunReport
from stet.repository import EpubRepository
from stet.services import CorrectionService, ParagraphProgress, ReviewService
from stet.tui.clients import ClientFactory, format_worker_error, open_editor_client, open_role_clients
from stet.tui.commands import SLASH_COMMANDS, execute_command
from stet.tui.modals import (
    BookSelectModal,
    DiffPreviewModal,
    ModelConfigModal,
    ModelFetcher,
    OptionsModal,
    ParagraphReviewModal,
)
from stet.tui.review import LiveChapter, LiveChapterModal
from stet.tui.state import SessionState, mask_secret
from stet.utils import select_chapters, stet_version

__all__ = ["SLASH_COMMANDS", "ClientFactory", "StetApp"]


def _checkpoint_settings(snap: SessionState) -> str:
    review_url, _, review_model, review_temp = snap.effective_reviewer()
    fidelity_url, _, fidelity_model, fidelity_temp = snap.effective_fidelity()
    return settings_fingerprint(
        language=snap.target_language,
        intensity=snap.edit_intensity,
        mode=snap.mode,
        chunk_limit=snap.max_chunk_tokens or None,
        glossary=snap.glossary,
        style_guide=snap.style_guide or None,
        structured_output=snap.structured_output,
        editor=(snap.editor_base_url, snap.editor_model, snap.editor_temperature),
        reviewer=(review_url, review_model, review_temp) if snap.style_review else None,
        fidelity=(fidelity_url, fidelity_model, fidelity_temp) if snap.fidelity else None,
    )


class _CommandInput(Input):
    """Recall submitted commands only in this prompt and only for this session."""

    BINDINGS = [
        Binding("up", "history(-1)", "Previous command", show=False),
        Binding("down", "history(1)", "Next command", show=False),
    ]

    def __init__(self) -> None:
        super().__init__(
            placeholder="Type a /command or use ↑ and ↓ for history (/book, /glossary, /run, /help)...",
            suggester=SuggestFromList(SLASH_COMMANDS, case_sensitive=False),
            id="command-input",
        )
        self._commands: list[str] = []
        self._position = 0
        self._draft = ""

    async def action_submit(self) -> None:
        command = self.value.strip()
        if command:
            self._commands.append(command)
        self._position = len(self._commands)
        self._draft = ""
        await super().action_submit()

    def action_history(self, step: int) -> None:
        end = len(self._commands)
        position = self._position + step
        if not 0 <= position <= end:
            return
        if self._position == end:
            self._draft = self.value
        self._position = position
        self.value = self._draft if position == end else self._commands[position]
        self.cursor_position = len(self.value)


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
        self._active_chapters: dict[int, LiveChapter] = {}
        self._chapter_results: dict[int, tuple[str, str]] = {}
        self._last_report: RunReport | None = None
        self._last_book: Book | None = None
        self._run_glossary: LearnedGlossary | None = None
        self._reedit_requests: SimpleQueue[int] | None = None
        self._chapter_reviews: dict[int, ChapterReviewContext] = {}
        self._committed_chapters: set[int] = set()
        self._pending_batch: set[int] = set()
        self._batch_continue_event: threading.Event | None = None
        self._fresh_commit_pending = False
        self._review_checkpoint: CheckpointStore | None = None

    def compose(self) -> ComposeResult:
        yield Static("", id="topbar")
        yield Static("", id="summary")
        with Horizontal(id="workspace"):
            with Vertical(id="chapters-pane"):
                yield Static("Chapters", classes="pane-title")
                yield DataTable(id="chapters", cursor_type="row", cursor_foreground_priority="renderable")
            with Vertical(id="log-pane"):
                yield Static("Console", classes="pane-title")
                yield RichLog(id="log", highlight=False, markup=True, wrap=True)
        with Horizontal(id="progress-row"):
            yield ProgressBar(total=100, show_eta=False, id="progress")
            yield Static("idle", id="metrics")
        with Horizontal(id="command-box"):
            yield Static(">", id="command-prefix")
            yield _CommandInput()
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#chapters", DataTable)
        table.add_column("#", key="idx")
        table.add_column("Chapter", key="chapter")
        table.add_column("Status", key="status")
        table.add_column("Try", key="attempt")
        self._refresh_ui()
        self._write_log(
            f"[bold cyan]stet v{stet_version()}[/] — interactive EPUB editor & translator\n"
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
            f"stet v{stet_version()}   │   {self.state.mode}   │   "
            f"model: {escape_markup(self.state.editor_model)} "
            f"({escape_markup(mask_secret(self.state.editor_api_key))})   │   "
            f"lang: {escape_markup(self.state.target_language)}   │   "
            f"intensity: {self.state.edit_intensity}   │   "
            f"temp: {temp_label}"
        )
        self.query_one("#topbar", Static).update(topbar)

        if self.state.book_path is not None:
            stop = self.state.final or self.state.chapter_count
            book_line = (
                f"[bold]Book:[/]     {escape_markup(str(self.state.book_path))} "
                f"({self.state.chapter_count} chapters, range {self.state.initial}..{stop} "
                f"-> {escape_markup(self.state.output_dir)}/)"
            )
        else:
            book_line = "[bold]Book:[/]     [yellow](none selected — press ^B or run /book)[/]"

        _, _, rev_model, _ = self.state.effective_reviewer()
        _, _, fid_model, _ = self.state.effective_fidelity()
        rev_desc = f"on ({escape_markup(rev_model)})" if self.state.style_review else "off"
        fid_desc = f"on ({escape_markup(fid_model)})" if self.state.fidelity else "off"
        mode_desc = "update (--no-copy)" if self.state.no_copy else "fresh copy"
        manual_suffix = " · [cyan]Manual review: on[/]" if self.state.manual_review else ""
        pipeline_line = (
            f"[bold]Pipeline:[/] Editor [{escape_markup(self.state.editor_base_url)}] · "
            f"Review [{rev_desc}] · Fidelity [{fid_desc}] · "
            f"Workers: {self.state.max_workers} · Output: {mode_desc}{manual_suffix}"
        )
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
            if idx in self._chapter_results and idx not in self.state.excluded:
                cells = self._chapter_cells(idx, *self._chapter_results[idx], color="green")
            else:
                cells = self._chapter_cells(idx, "excluded" if idx in self.state.excluded else "ready")
            table.add_row(*cells, key=key)

    def _chapter_cells(self, index: int, status: str, attempt: str = "-", color: str = "") -> tuple[Text, ...]:
        values = (f"{index:02d}", self.state.chapter_titles[index], status, attempt)
        if status == "translation failed":
            color = "red"
        return tuple(Text(value, style=color) for value in values)

    def _set_chapter_row(self, index: int, status: str, attempt: str = "-", *, done: bool = False) -> None:
        if done:
            live = self._active_chapters.pop(index, None)
            if live is not None:
                live.status = status
                live.stage = ""
                if self._last_book is not None and status in ("accepted", "kept original", "committed"):
                    chapter = self._last_book.chapters[index]
                    live.values = dict(enumerate(chapter.corrected or chapter.paragraphs))
                self._refresh_live_view(live)
            self._chapter_results[index] = (status, attempt)
        else:
            live = self._active_chapters.setdefault(index, LiveChapter(status))
            live.status = status
        if index not in self._row_keys:
            return
        table = self.query_one("#chapters", DataTable)
        color = "green" if done else "yellow"
        cells = self._chapter_cells(index, status, attempt, color)
        for column, cell in zip(("idx", "chapter", "status", "attempt"), cells, strict=True):
            table.update_cell(self._row_keys[index], column, cell, update_width=column == "status")

    def _modal_is_open(self) -> bool:
        return len(self.screen_stack) > 1

    def action_open_book_modal(self) -> None:
        if self._modal_is_open():
            return
        if self._pipeline_running:
            self._write_log("[yellow]Cannot change book while a run is in progress.[/]")
            return
        previous_book = self.state.book_path
        self.push_screen(BookSelectModal(self.state), self._on_book_modal_closed(previous_book))

    def action_open_model_modal(self) -> None:
        if self._modal_is_open():
            return
        if self._pipeline_running:
            self._write_log("[yellow]Cannot change model settings while a run is in progress.[/]")
            return
        self.push_screen(
            ModelConfigModal(self.state, model_fetcher=self._model_fetcher),
            self._on_modal_closed("Model configuration updated."),
        )

    def action_open_options_modal(self) -> None:
        if self._modal_is_open():
            return
        if self._pipeline_running:
            self._write_log("[yellow]Cannot change options while a run is in progress.[/]")
            return
        self.push_screen(OptionsModal(self.state), self._on_modal_closed("Editing options updated."))

    def _on_modal_closed(self, success_message: str) -> Callable[[bool | None], None]:
        previous_settings = self.state.mode, self.state.target_language

        def callback(changed: bool | None) -> None:
            if changed:
                if previous_settings != (self.state.mode, self.state.target_language):
                    self.reset_run_state()
                self._refresh_ui()
                self._write_log(f"[green]{success_message}[/]")
            self.query_one("#command-input", Input).focus()

        return callback

    def _on_book_modal_closed(self, previous_book: Path | None) -> Callable[[bool | None], None]:
        def callback(changed: bool | None) -> None:
            if changed:
                if self.state.book_path != previous_book:
                    self.reset_run_state()
                self._refresh_ui()
                self._write_log("[green]Book selection updated.[/]")
            self.query_one("#command-input", Input).focus()

        return callback

    def on_unmount(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._batch_continue_event is not None:
            self._batch_continue_event.set()

    def action_quit_app(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._batch_continue_event is not None:
            self._batch_continue_event.set()
        self.exit(0)

    def action_cancel_run(self) -> None:
        if self._modal_is_open():
            return
        if not self._pipeline_running or self._cancel_event is None:
            self._write_log("[dim]No active run to cancel.[/]")
            return
        self._cancel_event.set()
        if self._batch_continue_event is not None:
            self._batch_continue_event.set()
        self._write_log("[yellow]Cancellation requested — waiting for active requests to stop...[/]")

    def action_start_run(self) -> None:
        if self._modal_is_open():
            return
        if self._pipeline_running:
            self._write_log("[yellow]A run is already in progress.[/]")
            return
        if self.state.book_path is None:
            self._write_log("[red]No book selected. Use /book or ^B first.[/]")
            return
        try:
            selected = select_chapters(
                self.state.chapter_count, self.state.initial, self.state.final, self.state.excluded
            )
        except ValueError as exc:
            self._write_log(f"[red]Invalid chapter selection:[/] {escape_markup(str(exc))}")
            return
        self._chapter_reviews.clear()
        self._committed_chapters.clear()
        self._pending_batch.clear()
        self._batch_continue_event = None
        self._fresh_commit_pending = self.state.manual_review and not self.state.no_copy
        self._review_checkpoint = None
        self._reedit_requests = None if self.state.manual_review else SimpleQueue()
        self._populate_for_run(selected)
        self._pipeline_running = True
        self._cancel_event = threading.Event()
        self._run_pipeline_worker(self.state.snapshot(), self._cancel_event)

    def _test_endpoints(self) -> None:
        targets: list[tuple[list[str], str, str, str]] = []

        def add_target(role: str, url: str, key: str, model: str) -> None:
            for roles, existing_url, existing_key, existing_model in targets:
                if (existing_url, existing_key, existing_model) == (url, key, model):
                    roles.append(role)
                    return
            targets.append(([role], url, key, model))

        add_target("Editor", self.state.editor_base_url, self.state.editor_api_key, self.state.editor_model)
        if self.state.style_review:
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
            safe_url = escape_markup(url)
            safe_model = escape_markup(model)
            start = time.perf_counter()
            try:
                models = self._model_fetcher(url, key)
                elapsed = time.perf_counter() - start
                if not models:
                    msg = f"[yellow]![/] {label} ({safe_url}): reachable, but returned no models [{elapsed:.2f}s]"
                elif model in models:
                    msg = (
                        f"[green]✓[/] {label} ({safe_url}): OK — {len(models)} models; "
                        f"'{safe_model}' available [{elapsed:.2f}s]"
                    )
                else:
                    msg = (
                        f"[yellow]![/] {label} ({safe_url}): reachable ({len(models)} models), "
                        f"but '{safe_model}' not listed [{elapsed:.2f}s]"
                    )
            except OpenAIError as exc:
                elapsed = time.perf_counter() - start
                status = getattr(exc, "status_code", "n/a")
                msg = f"[red]✗[/] {label} ({safe_url}): failed ({type(exc).__name__}, HTTP status {status}) [{elapsed:.2f}s]"
            except Exception as exc:
                elapsed = time.perf_counter() - start
                msg = f"[red]✗[/] {label} ({safe_url}): failed ({type(exc).__name__}) [{elapsed:.2f}s]"
            self.call_from_thread(self._write_log, msg)

    def _populate_for_run(self, selected: Sequence[int]) -> None:
        self._active_chapters.clear()
        self._chapter_results.clear()
        table = self.query_one("#chapters", DataTable)
        table.clear()
        self._row_keys.clear()
        stop = self.state.final or self.state.chapter_count
        for idx in selected:
            key = str(idx)
            self._row_keys[idx] = key
            table.add_row(*self._chapter_cells(idx, "queued"), key=key)
        progress = self.query_one("#progress", ProgressBar)
        progress.update(total=max(len(selected), 1), progress=0)
        self.query_one("#metrics", Static).update(f"0/{len(selected)} chapters · starting...")
        self._write_log(
            f"[cyan]Starting run:[/] {escape_markup(str(self.state.book_path))} "
            f"({self.state.mode}, chapters {self.state.initial}..{stop}, lang={escape_markup(self.state.target_language)}, "
            f"intensity={self.state.edit_intensity})"
        )

    def reset_run_state(self) -> None:
        """Forget all per-book run state after the selected book changes."""
        self._active_chapters.clear()
        self._chapter_results.clear()
        self._last_book = None
        self._run_glossary = None
        self._chapter_reviews.clear()
        self._committed_chapters.clear()
        self._fresh_commit_pending = False
        self._pending_batch.clear()
        self._batch_continue_event = None
        self._last_report = None
        self._review_checkpoint = None

    def _set_active_book(self, book: Book, learned: LearnedGlossary | None) -> None:
        self._run_glossary = learned
        self._last_book = book

    def _refresh_live_view(self, live: LiveChapter, changed: range | None = None) -> None:
        screen = self.screen
        if isinstance(screen, LiveChapterModal) and screen.progress is live and screen.is_mounted:
            screen.refresh_progress(changed)

    def _paragraph_progress(self, book: Book, selected: Sequence[int], cancel: threading.Event) -> ParagraphProgress:
        indices = {book.chapters[i].source_path: i for i in selected}

        def report(chapter: Chapter, start: int, values: tuple[str, ...]) -> None:
            if not cancel.is_set():
                self.call_from_thread(self._update_paragraphs, cancel, indices[chapter.source_path], start, values)

        return report

    def _update_paragraphs(self, cancel: threading.Event, index: int, start: int, values: tuple[str, ...]) -> None:
        live = self._active_chapters.get(index)
        if live is None or cancel is not self._cancel_event:
            return
        live.values.update(enumerate(values, start))
        live.completed = start + len(values)
        self._refresh_live_view(live, range(start, live.completed))

    def _record_run_completion(
        self, book: Book, reviews: dict[int, ChapterReviewContext], report: RunReport | None
    ) -> None:
        self._last_book = book
        self._chapter_reviews.update(reviews)
        if report is not None:
            self._last_report = report

    def _activate_review_checkpoint(self, checkpoint: CheckpointStore) -> None:
        self._review_checkpoint = checkpoint
        self._committed_chapters.update(checkpoint.decisions)
        if checkpoint.decisions:
            self._fresh_commit_pending = False

    @work(thread=True, exclusive=True)
    def _run_pipeline_worker(self, snap: SessionState, cancel_event: threading.Event) -> None:
        if snap.book_path is None:
            self.call_from_thread(self._on_run_finished, "[red]No book selected.[/]")
            return
        try:
            book = EpubParser().parse(str(snap.book_path), protect_inline=snap.mode == "translation")
            selected = select_chapters(len(book.chapters), snap.initial, snap.final, snap.excluded)
            learned = snap.learned_glossary()
            self.call_from_thread(self._set_active_book, book, learned)
            repository = EpubRepository()
            destination = repository.output_path(book, snap.output_dir)
            if snap.no_copy and not destination.is_file():
                raise FileNotFoundError(f"Output EPUB not found: {destination}")

            chunk_limit = snap.max_chunk_tokens or None
            checkpoint_settings = _checkpoint_settings(snap)
            decisions_log = DecisionLog(destination, book, snap.mode, snap.target_language)
            self.call_from_thread(self._write_log, f"Decision log: {escape_markup(decisions_log.path.name)}")
            review_checkpoint = None
            if snap.resume and snap.manual_review:
                review_checkpoint = CheckpointStore.load(
                    destination.with_name(f"{destination.name}.stet-review.json"),
                    file_sha256(snap.book_path),
                    settings_hash=settings_fingerprint(
                        editing=checkpoint_settings,
                        chapters=list(selected),
                        fresh_copy=not snap.no_copy,
                        bilingual=snap.bilingual,
                        update_language=snap.update_language,
                    ),
                )
                decisions = review_checkpoint.decisions
                if decisions:
                    for idx, paragraphs in decisions.items():
                        if (
                            idx not in selected
                            or idx not in review_checkpoint.reviews
                            or (paragraphs and len(paragraphs) != len(book.chapters[idx].paragraphs))
                        ):
                            raise ValueError("Invalid saved review decision")
                        book.chapters[idx].corrected = list(paragraphs)
                    if cancel_event.is_set():
                        raise PipelineCancelledError("Manual review cancelled")
                    repository.replace_chapters(
                        book,
                        sorted(decisions),
                        snap.output_dir,
                        fresh_copy=not snap.no_copy,
                        bilingual=snap.bilingual,
                        target_language=snap.target_language if snap.update_language else None,
                    )
                    if learned:
                        for idx, paragraphs in decisions.items():
                            proposed = review_checkpoint.reviews[idx].proposed_names or {}
                            learned.learn(book.chapters[idx].paragraphs, paragraphs, proposed)
                self.call_from_thread(self._activate_review_checkpoint, review_checkpoint)
            with open_role_clients(self._client_factory, snap, learned=learned, cancel_event=cancel_event) as clients:
                progress = self._paragraph_progress(book, selected, cancel_event)
                pipeline = BookCorrectionPipeline(
                    CorrectionService(
                        clients.editor,
                        max_chunk_tokens=chunk_limit,
                        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                        cancel_event=cancel_event,
                        on_progress=progress,
                    ),
                    ReviewService(
                        clients.reviewer,
                        clients.fidelity,
                        randomize_order=True,
                        max_chunk_tokens=chunk_limit,
                        cancel_event=cancel_event,
                        on_progress=progress,
                    ),
                    repository,
                    max_workers=snap.max_workers,
                    opinion=snap.style_review,
                    fidelity=snap.fidelity,
                    output_dir=snap.output_dir,
                    fresh_copy=not snap.no_copy,
                    intensity=snap.edit_intensity,
                    mode=snap.mode,
                    enable_guards=True,
                    glossary=snap.glossary or None,
                    learned=learned,
                    resume=snap.resume and not snap.manual_review,
                    settings_hash=checkpoint_settings,
                    review_checkpoint=review_checkpoint,
                    bilingual=snap.bilingual,
                    target_language=snap.target_language,
                    target_language_metadata=snap.target_language if snap.update_language else None,
                    defer_save=snap.manual_review,
                    publish_incrementally=not snap.manual_review,
                    decision_log=decisions_log,
                    reedit_requests=self._reedit_requests,
                    on_event=lambda evt: self.call_from_thread(self._handle_pipeline_event, evt, cancel_event),
                    on_chapter_ready=lambda ctx: self.call_from_thread(self._store_chapter_review, ctx),
                    on_batch_wait=self._wait_for_batch_commit if snap.manual_review else None,
                    cancel_event=cancel_event,
                )
                pipeline.run(book, snap.initial, snap.final, excluded=snap.excluded)
                usage = clients.combined_usage()
                report = pipeline.last_report.with_usage(usage) if pipeline.last_report is not None else None
                if review_checkpoint is not None:
                    review_checkpoint.clear()
                self.call_from_thread(self._record_run_completion, book, dict(pipeline.chapter_reviews), report)

            usage_suffix = (
                f" ({usage.total_tokens:,} tokens across {usage.requests:,} request(s))"
                if (usage.total_tokens or usage.requests)
                else ""
            )
            if snap.manual_review:
                self.call_from_thread(
                    self._on_run_finished,
                    f"[bold cyan]Manual review ready[/]{usage_suffix} — double-click any chapter (or press Enter) "
                    "to inspect side-by-side diffs & verdicts, or run [bold]/commit[/] to save all.",
                )
            else:
                warning = report.translation_warning() if report and snap.mode == "translation" else ""
                summary = (
                    f"[bold red]{warning}[/] Use /retry N to try a row again.{usage_suffix}"
                    if warning
                    else f"[bold green]Saved {escape_markup(str(destination))}[/]{usage_suffix} "
                    "[dim](double-click any chapter to inspect diffs & verdicts)[/]"
                )
                self.call_from_thread(self._on_run_finished, summary, True)
        except PipelineCancelledError:
            self.call_from_thread(
                self._on_run_finished, "[yellow]Run cancelled. Saved chapters remain in the output.[/]"
            )
        except Exception as exc:
            self.call_from_thread(self._on_run_finished, format_worker_error("Model request", exc))

    def _handle_pipeline_event(
        self, event: PipelineEvent, cancel: threading.Event | None = None, single_book: Book | None = None
    ) -> None:
        if cancel is not None and cancel is not self._cancel_event:
            return
        if single_book is not None:
            if event.chapter_index is None:
                return
            if self._last_book is None:
                self._last_book = single_book
        if event.stage == "attempt_rejected" and event.chapter_index is not None:
            self._write_log(
                f"[yellow]Chapter {event.chapter_index:02d} attempt {event.attempt}/3 rejected[/] — "
                f"{escape_markup(event.reason)}"
            )
            return
        done = event.stage in ("accepted", "kept_original", "translation_failed", "skipped")
        if event.chapter_index is not None and event.chapter_index in self._row_keys:
            stage_labels = {
                "editing": "editing...",
                "reviewing": "reviewing...",
                "fidelity": "fidelity...",
                "re_editing": f"re-editing ({event.attempt}/3)...",
                "accepted": "accepted",
                "kept_original": "kept original",
                "translation_failed": "translation failed",
                "skipped": "skipped",
            }
            label = (
                "committed"
                if event.chapter_index in self._committed_chapters and event.message == "resumed from checkpoint"
                else stage_labels.get(event.stage, event.stage)
            )
            index = event.chapter_index
            previous = self._active_chapters.get(index)
            if previous is not None:
                finished = {
                    "editing": "edited",
                    "re_editing": "re-edited",
                    "reviewing": "reviewed",
                    "fidelity": "fidelity check finished",
                }.get(previous.stage)
                if finished:
                    self._write_log(f"Chapter {index:02d} {finished}.")
            suffix = " (resumed)" if event.message == "resumed from checkpoint" else ""
            if event.message == "re-edit rejected":
                self._write_log(f"Chapter {index:02d} re-edit rejected. Previous result retained.")
            else:
                self._write_log(f"Chapter {index:02d} {label}{suffix}")
            if done and single_book is not None:
                # The single-chapter worker still has to publish or open manual review.
                return
            self._set_chapter_row(index, label, str(event.attempt or "-"), done=done)
            if not done:
                live = self._active_chapters[index]
                live.stage = event.stage
                live.completed = 0
                self._refresh_live_view(live, range(0))
        if done:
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

    def _on_run_finished(self, summary: str, saved: bool = False) -> None:
        self._pipeline_running = False
        if not saved:
            self._reedit_requests = None
        if self._active_chapters:
            for live in self._active_chapters.values():
                live.status = "Stopped · incomplete"
                live.stage = ""
                self._refresh_live_view(live, range(0))
            self._active_chapters.clear()
            self._populate_chapter_table()
        self._cancel_event = None
        self._pending_batch.clear()
        self._batch_continue_event = None
        self._write_log(summary)
        self._finish_reedits()

    def _finish_reedits(self) -> None:
        # A click can land after the last worker exits and before the saved event reaches the UI.
        if self._reedit_requests is not None and not self._reedit_requests.empty():
            self._start_retry_chapter(self._reedit_requests.get_nowait(), "")
        else:
            self._reedit_requests = None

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
        execute_command(self, raw)

    def _apply_ai_glossary(self, proposed: dict[str, str]) -> None:
        added: list[str] = []
        for src, dst in proposed.items():
            if src not in self.state.glossary:
                self.state.glossary[src] = dst
                added.append(f"{escape_markup(src)} -> {escape_markup(dst)}")
        if added:
            self.state.save_book_glossary()
            self._write_log("[green]AI glossary added:[/] " + ", ".join(added))
        else:
            self._write_log("[dim]AI scan found no new glossary terms.[/]")

    def _start_ai_glossary_scan(self) -> None:
        self._pipeline_running = True
        self._cancel_event = threading.Event()
        self._ai_glossary_scan_worker(self.state.snapshot(), self._cancel_event)

    @work(thread=True)
    def _ai_glossary_scan_worker(self, snap: SessionState, cancel_event: threading.Event) -> None:
        if snap.book_path is None:
            self.call_from_thread(self._on_run_finished, "[red]Select a book first (/book).[/]")
            return
        try:
            book = EpubParser().parse(str(snap.book_path))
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
                self.call_from_thread(self._on_run_finished, "[dim]No text found to scan.[/]")
                return
            with open_editor_client(
                self._client_factory, snap, include_editing_context=False, cancel_event=cancel_event
            ) as client:
                proposed = client.extract_glossary("\n\n".join(sample_parts))
            self.call_from_thread(self._finish_ai_glossary_scan, proposed)
        except Exception as exc:
            self.call_from_thread(self._on_run_finished, format_worker_error("AI glossary scan", exc))

    def _finish_ai_glossary_scan(self, proposed: dict[str, str]) -> None:
        self._pipeline_running = False
        self._cancel_event = None
        self._apply_ai_glossary(proposed)

    def _request_reedit(self, index: int) -> None:
        if not self._pipeline_running:
            self._start_retry_chapter(index, "")
        elif self._reedit_requests is not None and index not in self._active_chapters:
            self._set_chapter_row(index, "re-edit queued")
            self._reedit_requests.put(index)
            self._write_log(f"Chapter {index:02d} queued for re-edit.")

    def _on_chapter_retried(self, book: Book, ctx: ChapterReviewContext, dest: Path) -> None:
        self._pipeline_running = False
        self._cancel_event = None
        index = ctx.chapter_index
        if self._last_book is None:
            self._last_book = book
        else:
            self._last_book.chapters[index] = book.chapters[index]
        self._store_chapter_review(ctx)
        self._set_chapter_row(index, "accepted", done=True)
        self._write_log(f"[bold green]Updated chapter {index:02d} in {escape_markup(str(dest))}[/]")
        self._finish_reedits()

    def _start_retry_chapter(self, index: int, feedback: str) -> None:
        self._pipeline_running = True
        self._set_chapter_row(index, "retrying...")
        self._cancel_event = threading.Event()
        self._retry_chapter_worker(index, feedback, self.state.snapshot(), self._cancel_event)

    def _evaluate_single_chapter(
        self,
        book: Book,
        index: int,
        snap: SessionState,
        cancel_event: threading.Event,
        *,
        feedback: str | None = None,
    ) -> ChapterReviewContext | None:
        """Run the same checks for a retry or a single manual review, deferring publication."""
        chunk_limit = snap.max_chunk_tokens or None
        progress = self._paragraph_progress(book, [index], cancel_event)
        learned = snap.learned_glossary()
        with open_role_clients(self._client_factory, snap, learned=learned, cancel_event=cancel_event) as clients:
            pipeline = BookCorrectionPipeline(
                CorrectionService(
                    clients.editor,
                    initial_feedback=feedback or "",
                    on_progress=progress,
                    max_chunk_tokens=chunk_limit,
                    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                    cancel_event=cancel_event,
                ),
                ReviewService(
                    clients.reviewer,
                    clients.fidelity,
                    randomize_order=True,
                    on_progress=progress,
                    max_chunk_tokens=chunk_limit,
                    cancel_event=cancel_event,
                ),
                EpubRepository(),
                max_workers=1,
                opinion=snap.style_review,
                fidelity=snap.fidelity,
                output_dir=snap.output_dir,
                fresh_copy=not snap.no_copy,
                intensity=snap.edit_intensity,
                mode=snap.mode,
                enable_guards=True,
                glossary=snap.glossary or None,
                learned=learned,
                resume=False,
                bilingual=snap.bilingual,
                target_language=snap.target_language,
                target_language_metadata=snap.target_language if snap.update_language else None,
                defer_save=True,
                decision_log=DecisionLog(
                    EpubRepository.output_path(book, snap.output_dir),
                    book,
                    snap.mode,
                    snap.target_language,
                    reedit=feedback is not None,
                ),
                on_event=lambda evt: self.call_from_thread(self._handle_pipeline_event, evt, cancel_event, book),
                on_batch_wait=(lambda _batch: True) if feedback is None else None,
                cancel_event=cancel_event,
            )
            pipeline.run(book, index, index + 1)
        return pipeline.chapter_reviews.get(index)

    @work(thread=True)
    def _retry_chapter_worker(
        self, index: int, feedback: str, snap: SessionState, cancel_event: threading.Event
    ) -> None:
        if snap.book_path is None:
            self.call_from_thread(self._on_run_finished, "[red]No book selected.[/]")
            return
        try:
            book = EpubParser().parse(str(snap.book_path), protect_inline=snap.mode == "translation")
            chapter = book.chapters[index]
            if not chapter.paragraphs:
                self.call_from_thread(self._on_run_finished, f"[dim]Chapter {index:02d} has no editable paragraphs.[/]")
                return
            ctx = self._evaluate_single_chapter(book, index, snap, cancel_event, feedback=feedback)
            if ctx is None or ctx.auto_outcome != "accepted":
                self.call_from_thread(
                    self._on_run_finished, f"[yellow]Retry for chapter {index:02d} rejected. Output unchanged.[/]"
                )
                return
            repo = EpubRepository()
            dest = repo.output_path(book, snap.output_dir)
            fresh = (not snap.no_copy) and (not dest.is_file())
            if cancel_event.is_set():
                raise PipelineCancelledError("Retry cancelled")
            repo.replace_chapters(
                book,
                [index],
                snap.output_dir,
                fresh_copy=fresh,
                bilingual=snap.bilingual,
                target_language=snap.target_language if snap.update_language else None,
            )
            # A resumed run must not republish the older chapter over this replacement.
            if snap.resume and checkpoint_path(dest).is_file():
                store = CheckpointStore.load(
                    checkpoint_path(dest), file_sha256(snap.book_path), settings_hash=_checkpoint_settings(snap)
                )
                if store.chapters:
                    store.record(index, chapter.corrected)
            if learned := snap.learned_glossary():
                learned.learn(chapter.paragraphs, chapter.corrected, chapter.proposed_names)
            self.call_from_thread(self._on_chapter_retried, book, ctx, dest)
        except PipelineCancelledError:
            self.call_from_thread(self._on_run_finished, "[yellow]Retry cancelled. Output unchanged.[/]")
        except Exception as exc:
            self.call_from_thread(self._on_run_finished, format_worker_error("Chapter retry", exc))

    def _start_diff_preview(self, index: int) -> None:
        self._pipeline_running = True
        self._cancel_event = threading.Event()
        self._diff_preview_worker(index, self.state.snapshot(), self._cancel_event)

    @work(thread=True)
    def _diff_preview_worker(self, index: int, snap: SessionState, cancel_event: threading.Event) -> None:
        if snap.book_path is None:
            self.call_from_thread(self._on_run_finished, "[red]No book selected.[/]")
            return
        try:
            book = EpubParser().parse(str(snap.book_path), protect_inline=snap.mode == "translation")
            chapter = book.chapters[index]
            if not chapter.paragraphs:
                self.call_from_thread(self._on_run_finished, f"[dim]Chapter {index:02d} has no editable paragraphs.[/]")
                return
            learned = snap.learned_glossary()
            with open_editor_client(self._client_factory, snap, learned=learned, cancel_event=cancel_event) as editor:
                service = CorrectionService(
                    editor,
                    max_chunk_tokens=snap.max_chunk_tokens or None,
                    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                    cancel_event=cancel_event,
                )
                service.correct(chapter)
            guard_note = check_paragraph_guards(
                chapter.paragraphs,
                chapter.corrected,
                intensity=snap.edit_intensity,
                mode=snap.mode,
                glossary=snap.glossary,
                learned_glossary=learned.entries if learned else None,
                source_language=chapter.source_language,
                target_language=snap.target_language,
            )
            self.call_from_thread(
                self._open_diff_modal,
                index,
                Path(chapter.source_path).name,
                list(chapter.paragraphs),
                list(chapter.corrected),
                guard_note,
            )
        except Exception as exc:
            self.call_from_thread(self._on_run_finished, format_worker_error("Diff preview", exc))

    def _open_diff_modal(
        self,
        chapter_index: int,
        chapter_name: str,
        originals: list[str],
        edited: list[str],
        guard_note: str | None,
    ) -> None:
        self._pipeline_running = False
        self._cancel_event = None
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

    def _review_modal_allowed(self, index: int) -> bool:
        if not self._pipeline_running:
            return True
        return index in self._pending_batch and self._batch_continue_event is not None

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id != "chapters" or self._modal_is_open():
            return
        raw_key = event.row_key.value
        if not isinstance(raw_key, str) or not raw_key.isdigit():
            return
        index = int(raw_key)
        if index in self.state.excluded:
            self._write_log(f"[dim]Chapter {index:02d} is excluded from the run.[/]")
            return
        ctx = self._chapter_reviews.get(index)
        if not self._review_modal_allowed(index):
            live = self._active_chapters.get(index)
            if self._last_book is not None and (
                live is not None or (index in self._chapter_results and ctx is not None)
            ):
                chapter = self._last_book.chapters[index]
                if live is None:
                    live = LiveChapter(self._chapter_results[index][0])
                    live.values = dict(enumerate(ctx.edited if ctx else chapter.corrected or chapter.paragraphs))
                self.push_screen(
                    LiveChapterModal(
                        index, tuple(chapter.paragraphs), live, can_reedit=self._reedit_requests is not None
                    ),
                    lambda retry: self._request_reedit(index) if retry else None,
                )
            else:
                self._write_log(f"[dim]Chapter {index:02d} is still in progress or queued.[/]")
            return
        if ctx is not None and self._last_book is not None:
            self._open_single_chapter_review_modal(self._last_book, index, ctx)
            return
        if not self._pipeline_running and self.state.book_path is not None:
            self._write_log(f"[cyan]Running edit & checks for manual review of chapter {index:02d}...[/]")
            self._start_single_chapter_review(index)
            return
        self._write_log(f"[dim]Chapter {index:02d} is still in progress or queued.[/]")

    def _commit_chapters(self, book: Book, indices: list[int], *, label: str) -> None:
        if self.state.mode == "translation":
            for idx in indices:
                ctx = self._chapter_reviews.get(idx)
                if ctx and ctx.auto_outcome == "translation_failed" and not book.chapters[idx].corrected:
                    raise ValueError(
                        f"Translation failed for row {idx}. Use /retry {idx} or edit it before committing."
                    )
        repo = EpubRepository()
        dest = repo.output_path(book, self.state.output_dir)
        fresh = self._fresh_commit_pending or ((not self.state.no_copy) and (not dest.is_file()))
        if self._pipeline_running and self._review_checkpoint is not None:
            self._review_checkpoint.record_decisions({idx: list(book.chapters[idx].corrected) for idx in indices})
        repo.replace_chapters(
            book,
            indices,
            self.state.output_dir,
            fresh_copy=fresh,
            bilingual=self.state.bilingual,
            target_language=self.state.target_language if self.state.update_language else None,
        )
        self._fresh_commit_pending = False
        learned = self._run_glossary if self._pipeline_running else self.state.learned_glossary()
        for idx in indices:
            if learned:
                chapter = book.chapters[idx]
                learned.learn(chapter.paragraphs, chapter.corrected, chapter.proposed_names)
            self._committed_chapters.add(idx)
            self._pending_batch.discard(idx)
            _, attempt = self._chapter_results.get(idx, ("", "-"))
            self._set_chapter_row(idx, "committed", attempt, done=True)
        self._write_log(f"[bold green]Committed {label} to {escape_markup(str(dest))}[/]")
        if self._batch_continue_event is not None and not self._pending_batch:
            self._batch_continue_event.set()

    def _handle_commit_command(self) -> None:
        if self._pipeline_running and not self._pending_batch:
            self._write_log("[yellow]Cannot commit while chapters are actively editing.[/]")
            return
        if self._last_book is None or not self._chapter_reviews:
            self._write_log("[dim]No reviewed chapters to commit. Run /run first.[/]")
            return
        indices = sorted(self._pending_batch) if self._pending_batch else sorted(self._chapter_reviews)
        try:
            self._commit_chapters(self._last_book, indices, label=f"{len(indices)} chapter(s)")
        except Exception as exc:
            self._write_log(format_worker_error("Commit", exc))

    def _start_single_chapter_review(self, index: int) -> None:
        self._pipeline_running = True
        self._set_chapter_row(index, "reviewing...")
        self._cancel_event = threading.Event()
        self._single_chapter_review_worker(index, self.state.snapshot(), self._cancel_event)

    @work(thread=True)
    def _single_chapter_review_worker(self, index: int, snap: SessionState, cancel_event: threading.Event) -> None:
        if snap.book_path is None:
            self.call_from_thread(self._on_run_finished, "[red]No book selected.[/]")
            return
        try:
            book = EpubParser().parse(str(snap.book_path), protect_inline=snap.mode == "translation")
            ctx = self._evaluate_single_chapter(book, index, snap, cancel_event)
            if ctx is None:
                self.call_from_thread(self._on_run_finished, f"[dim]Chapter {index:02d} has no editable paragraphs.[/]")
                return
            self.call_from_thread(self._finish_single_chapter_review, book, index, ctx)
        except PipelineCancelledError:
            self.call_from_thread(self._on_run_finished, "[yellow]Manual review cancelled.[/]")
        except Exception as exc:
            self.call_from_thread(self._on_run_finished, format_worker_error("Manual review", exc))

    def _finish_single_chapter_review(self, book: Book, index: int, ctx: ChapterReviewContext) -> None:
        self._pipeline_running = False
        self._set_chapter_row(index, "reviewed", done=True)
        self._cancel_event = None
        if isinstance(self.screen, LiveChapterModal) and self.screen.index == index:
            self.pop_screen()
        if self._last_book is not None and self._last_book.source_epub == book.source_epub:
            self._last_book.chapters[index].corrected = list(book.chapters[index].corrected)
            self._last_book.chapters[index].proposed_names = dict(book.chapters[index].proposed_names)
            target_book = self._last_book
        else:
            target_book = book
        self._open_single_chapter_review_modal(target_book, index, ctx)

    def _open_single_chapter_review_modal(self, book: Book, index: int, ctx: ChapterReviewContext) -> None:
        if not self._review_modal_allowed(index):
            self._write_log(f"[dim]Chapter {index:02d} is still in progress or queued.[/]")
            return
        self._last_book = book
        self._chapter_reviews[index] = ctx

        def on_close(decision: list[str] | Literal["reedit"] | None) -> None:
            if decision == "reedit":
                self._request_reedit(index)
                return
            if decision is None:
                return
            chapter = book.chapters[index]
            chapter.corrected = [] if decision == chapter.paragraphs else list(decision)
            try:
                self._commit_chapters(book, [index], label=f"reviewed chapter {index:02d}")
            except Exception as exc:
                self._write_log(format_worker_error("Commit", exc))

        can_reedit = not self._pipeline_running and index in self._chapter_results
        self.push_screen(ParagraphReviewModal(ctx, can_reedit=can_reedit), on_close)
