"""Run chapter edits and checks in parallel, then commit the EPUB update."""

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from stet.checkpoint import CheckpointStore, checkpoint_path, file_sha256
from stet.domain import Book, Chapter
from stet.guards import find_paragraph_guard_issue
from stet.prompts import EditIntensity
from stet.report import ChapterOutcome, ChapterReport, RunReport
from stet.repository import EpubRepository
from stet.services import CorrectionService, ReviewService
from stet.utils import estimate_tokens

logger = logging.getLogger(__name__)

PipelineStage = Literal[
    "editing",
    "reviewing",
    "fidelity",
    "re_editing",
    "accepted",
    "kept_original",
    "skipped",
    "saving",
    "saved",
    "cancelled",
]


class PipelineCancelledError(Exception):
    """Raised when a pipeline run is cooperatively cancelled."""


@dataclass(frozen=True)
class PipelineEvent:
    """Structured progress update emitted by BookCorrectionPipeline."""

    stage: PipelineStage
    chapter_index: int | None = None
    source_path: str = ""
    attempt: int = 1
    completed: int = 0
    total: int = 0
    elapsed: float = 0.0
    tokens_per_sec: float = 0.0
    message: str = ""


class BookCorrectionPipeline:
    """Runs correction and review across book chapters in parallel."""

    def __init__(
        self,
        correction_service: CorrectionService,
        review_service: ReviewService,
        repository: EpubRepository,
        max_workers: int = 4,
        opinion: bool = True,
        fidelity: bool = True,
        output_dir: str = "",
        *,
        fresh_copy: bool = False,
        intensity: EditIntensity = "balanced",
        enable_guards: bool = False,
        glossary: dict[str, str] | None = None,
        resume: bool = False,
        bilingual: bool = False,
        target_language_metadata: str | None = None,
        on_event: Callable[[PipelineEvent], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("Maximum workers must be at least 1")
        self._correction = correction_service
        self._review = review_service
        self._repo = repository
        self._max_workers = max_workers
        self._opinion = opinion
        self._fidelity = fidelity
        self._output_dir = output_dir
        self._fresh_copy = fresh_copy
        self._intensity = intensity
        self._enable_guards = enable_guards
        self._glossary = glossary
        self._resume = resume
        self._bilingual = bilingual
        self._target_language_metadata = target_language_metadata
        self._on_event = on_event
        self._cancel_event = cancel_event
        self.last_report: RunReport | None = None

    def _emit(self, event: PipelineEvent) -> None:
        if self._on_event is not None:
            self._on_event(event)

    def _check_cancelled(self) -> None:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise PipelineCancelledError("Processing cancelled")

    @staticmethod
    def chapter_range(book: Book, initial: int, final: int) -> range:
        """Return the validated, zero-based range of chapters to process."""
        count = len(book.chapters)
        if not 0 <= initial <= count:
            raise ValueError("Initial chapter out of range")
        if not 0 <= final <= count:
            raise ValueError("Final chapter out of range")
        stop = final or count
        if stop < initial:
            raise ValueError("Final must be >= initial")
        return range(initial, stop)

    def _feedback(self, chapter: Chapter, index: int, attempt: int, total: int) -> tuple[str, list[int] | None] | None:
        self._check_cancelled()
        if not any(paragraph.strip() for paragraph in chapter.corrected):
            return ("Return the chapter text with its original paragraphs.", None)
        if len(chapter.corrected) != len(chapter.paragraphs):
            return ("Return one result per input paragraph, using an empty string for a removed watermark.", None)
        if self._enable_guards:
            guard_issue = find_paragraph_guard_issue(
                chapter.paragraphs,
                chapter.corrected,
                intensity=self._intensity,
                glossary=self._glossary,
            )
            if guard_issue is not None:
                para_idx, message = guard_issue
                return (message, [para_idx] if para_idx is not None else None)
        if self._opinion:
            self._emit(
                PipelineEvent(
                    stage="reviewing",
                    chapter_index=index,
                    source_path=chapter.source_path,
                    attempt=attempt,
                    total=total,
                )
            )
            verdict = self._review.review(chapter)
            if verdict.better == "TEXT_A":
                return (
                    verdict.recommendation
                    or verdict.reasoning
                    or "Improve fluency while preserving the original meaning.",
                    None,
                )
        if self._fidelity:
            self._check_cancelled()
            self._emit(
                PipelineEvent(
                    stage="fidelity",
                    chapter_index=index,
                    source_path=chapter.source_path,
                    attempt=attempt,
                    total=total,
                )
            )
            fidelity = self._review.check_fidelity(chapter)
            if fidelity.has_issues:
                base = fidelity.recommendation or fidelity.issues
                if fidelity.flagged_paragraphs:
                    indices_str = ", ".join(str(i) for i in fidelity.flagged_paragraphs)
                    return (f"Focus on paragraph(s) {indices_str}: {base}", list(fidelity.flagged_paragraphs))
                return (base, None)
        return None

    def _correct_chapter(self, chapter: Chapter, index: int, total: int) -> tuple[ChapterOutcome, int, tuple[str, ...]]:
        self._check_cancelled()
        chapter.corrected = []
        if not chapter.paragraphs:
            return ("skipped", 0, ())
        self._emit(
            PipelineEvent(
                stage="editing",
                chapter_index=index,
                source_path=chapter.source_path,
                attempt=1,
                total=total,
            )
        )
        self._correction.correct(chapter)
        feedback_history: list[str] = []
        for attempt in range(3):
            result = self._feedback(chapter, index, attempt + 1, total)
            if result is None:
                return ("accepted", attempt + 1, tuple(feedback_history))
            feedback, flagged = result
            feedback_history.append(feedback)
            if attempt < 2:
                self._check_cancelled()
                logger.info("Re-editing chapter %d after check %d", index, attempt + 1)
                self._emit(
                    PipelineEvent(
                        stage="re_editing",
                        chapter_index=index,
                        source_path=chapter.source_path,
                        attempt=attempt + 2,
                        total=total,
                        message=feedback,
                    )
                )
                if flagged:
                    self._correction.correct_with_feedback(chapter, feedback, flagged_paragraphs=flagged)
                else:
                    self._correction.correct_with_feedback(chapter, feedback)
        logger.warning("Keeping original text for chapter %d after three unsuccessful attempts", index)
        chapter.corrected = []
        return ("kept_original", 3, tuple(feedback_history))

    @staticmethod
    def _chapter_report(
        chapter: Chapter,
        index: int,
        outcome: ChapterOutcome,
        attempts: int,
        feedback_history: tuple[str, ...] = (),
    ) -> ChapterReport:
        changed = (
            sum(1 for orig, new in zip(chapter.paragraphs, chapter.corrected, strict=True) if orig != new)
            if outcome == "accepted" and len(chapter.corrected) == len(chapter.paragraphs)
            else 0
        )
        return ChapterReport(
            chapter_index=index,
            source_path=chapter.source_path,
            status=outcome,
            attempts=attempts,
            paragraphs=len(chapter.paragraphs),
            changed_paragraphs=changed,
            feedback_history=feedback_history,
        )

    def run(self, book: Book, initial: int = 0, final: int = 0) -> None:
        """Run correction on the specified range and save all selected chapters together."""
        indices = self.chapter_range(book, initial, final)
        total = len(indices)
        book_name = Path(book.source_epub).name if book.source_epub else "(unnamed book)"
        if not indices:
            if self._fresh_copy:
                self._emit(PipelineEvent(stage="saving", total=0))
                self._repo.save_copy(book, self._output_dir)
                self._emit(PipelineEvent(stage="saved", total=0))
            self.last_report = RunReport(book_name=book_name, elapsed_seconds=0.0, chapters=())
            return

        start = time.perf_counter()
        completed_tokens = 0
        completed = 0
        store: CheckpointStore | None = None
        pending_indices = list(indices)
        chapter_reports: dict[int, ChapterReport] = {}

        if self._resume:
            dest = self._repo.output_path(book, self._output_dir)
            source_hash = file_sha256(Path(book.source_epub)) if book.source_epub else ""
            store = CheckpointStore.load(checkpoint_path(dest), source_hash)
            remaining: list[int] = []
            for idx in indices:
                if idx in store.chapters:
                    restored = store.chapters[idx]
                    book.chapters[idx].corrected = list(restored)
                    completed += 1
                    outcome: ChapterOutcome = "accepted" if restored else "kept_original"
                    chapter_reports[idx] = self._chapter_report(book.chapters[idx], idx, outcome, 0)
                    self._emit(
                        PipelineEvent(
                            stage=outcome,
                            chapter_index=idx,
                            source_path=book.chapters[idx].source_path,
                            attempt=0,
                            completed=completed,
                            total=total,
                            elapsed=0.0,
                            tokens_per_sec=0.0,
                            message="resumed from checkpoint",
                        )
                    )
                else:
                    remaining.append(idx)
            pending_indices = remaining

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {executor.submit(self._correct_chapter, book.chapters[i], i, total): i for i in pending_indices}
            try:
                for future in as_completed(futures):
                    outcome, attempts, feedback_history = future.result()
                    index = futures[future]
                    chapter_reports[index] = self._chapter_report(
                        book.chapters[index], index, outcome, attempts, feedback_history
                    )
                    if store is not None:
                        store.record(index, book.chapters[index].corrected)
                    self._check_cancelled()
                    completed += 1
                    completed_tokens += estimate_tokens("\n\n".join(book.chapters[index].paragraphs))
                    elapsed = time.perf_counter() - start
                    tok_per_sec = completed_tokens / elapsed if elapsed else 0.0
                    logger.info(
                        "[%d/%d] Chapter %d | %.1fs elapsed | %.0f estimated input tok/s",
                        completed,
                        total,
                        index,
                        elapsed,
                        tok_per_sec,
                    )
                    self._emit(
                        PipelineEvent(
                            stage=outcome,
                            chapter_index=index,
                            source_path=book.chapters[index].source_path,
                            attempt=attempts,
                            completed=completed,
                            total=total,
                            elapsed=elapsed,
                            tokens_per_sec=tok_per_sec,
                        )
                    )
            except PipelineCancelledError:
                for pending in futures:
                    pending.cancel()
                self._emit(PipelineEvent(stage="cancelled", total=total, elapsed=time.perf_counter() - start))
                raise
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise

        self._check_cancelled()
        elapsed = time.perf_counter() - start
        self._emit(PipelineEvent(stage="saving", completed=total, total=total, elapsed=elapsed))
        if self._bilingual or self._target_language_metadata:
            self._repo.replace_chapters(
                book,
                indices,
                self._output_dir,
                fresh_copy=self._fresh_copy,
                bilingual=self._bilingual,
                target_language=self._target_language_metadata,
            )
        else:
            self._repo.replace_chapters(book, indices, self._output_dir, fresh_copy=self._fresh_copy)
        if store is not None:
            store.clear()
        total_elapsed = time.perf_counter() - start
        self.last_report = RunReport(
            book_name=book_name,
            elapsed_seconds=total_elapsed,
            chapters=tuple(chapter_reports[i] for i in indices if i in chapter_reports),
        )
        self._emit(PipelineEvent(stage="saved", completed=total, total=total, elapsed=total_elapsed))
