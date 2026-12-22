"""Run chapter edits and checks in parallel, then commit the EPUB update."""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import suppress
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Literal

from stet.checkpoint import CheckpointStore, ReviewDraft, checkpoint_path, file_sha256
from stet.domain import Book, Chapter
from stet.glossary import LearnedGlossary
from stet.guards import iter_paragraph_guard_issues
from stet.llm import OutputLimitError, RequestCancelledError
from stet.models import FidelityCheck, ReviewVerdict
from stet.prompts import EditIntensity, Mode
from stet.report import ChapterOutcome, ChapterReport, DecisionLog, RunReport
from stet.repository import EpubRepository
from stet.services import ChunkedFidelityCheck, CorrectionService, ReviewService
from stet.utils import estimate_tokens, is_xml_text, select_chapters, validate_chapter_range

logger = logging.getLogger(__name__)

PipelineStage = Literal[
    "editing",
    "reviewing",
    "fidelity",
    "re_editing",
    "attempt_rejected",
    "accepted",
    "kept_original",
    "translation_failed",
    "skipped",
    "saving",
    "saved",
    "cancelled",
]


def style_review_enabled(mode: Mode, opinion: bool) -> bool:
    """Only compare alternatives written in the same language during correction."""
    return mode == "correction" and opinion


class PipelineCancelledError(RequestCancelledError):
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
    reason: str = ""


@dataclass(frozen=True)
class ChapterReviewContext:
    """Data presented for optional manual per-paragraph review before committing a chapter."""

    chapter_index: int
    source_path: str
    originals: tuple[str, ...]
    edited: tuple[str, ...]
    guard_note: str | None = None
    review_verdict: ReviewVerdict | None = None
    fidelity_check: FidelityCheck | None = None
    auto_outcome: ChapterOutcome = "accepted"


@dataclass(frozen=True)
class _EvaluationResult:
    reason: str = ""
    repairs: dict[int, str] | None = None
    feedback: str | None = None
    flagged_paragraphs: list[int] | None = None
    guard_note: str | None = None
    review_verdict: ReviewVerdict | None = None
    fidelity_check: FidelityCheck | None = None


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
        mode: Mode = "correction",
        enable_guards: bool = False,
        glossary: dict[str, str] | None = None,
        learned: LearnedGlossary | None = None,
        decision_log: DecisionLog | None = None,
        resume: bool = False,
        settings_hash: str = "",
        review_checkpoint: CheckpointStore | None = None,
        bilingual: bool = False,
        target_language_metadata: str | None = None,
        target_language: str = "",
        defer_save: bool = False,
        publish_incrementally: bool = False,
        reedit_requests: SimpleQueue[int] | None = None,
        on_event: Callable[[PipelineEvent], None] | None = None,
        on_chapter_ready: Callable[[ChapterReviewContext], None] | None = None,
        on_batch_wait: Callable[[list[int]], bool] | None = None,
        on_chapter_review: Callable[[ChapterReviewContext], list[str] | None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("Maximum workers must be at least 1")
        self._correction = correction_service
        self._review = review_service
        self._repo = repository
        self._max_workers = max_workers
        self._opinion = style_review_enabled(mode, opinion)
        self._fidelity = fidelity
        self._output_dir = output_dir
        self._fresh_copy = fresh_copy
        self._intensity = intensity
        self._mode = mode
        self._enable_guards = enable_guards
        self._glossary = glossary
        self._learned = learned
        self._decision_log = decision_log
        self._resume = resume
        self._settings_hash = settings_hash
        self._review_checkpoint = review_checkpoint
        self._bilingual = bilingual
        self._target_language_metadata = target_language_metadata
        self._target_language = target_language or target_language_metadata or ""
        self._defer_save = defer_save
        self._incremental = (
            publish_incrementally and not defer_save and on_chapter_review is None and on_batch_wait is None
        )
        self._reedit_requests = reedit_requests if self._incremental else None
        self._published = False
        self._pending_notices: set[int] = set()
        self._on_event = on_event
        self._on_chapter_ready = on_chapter_ready
        self._on_batch_wait = on_batch_wait
        self._on_chapter_review = on_chapter_review
        self._cancel_event = cancel_event
        self.last_report: RunReport | None = None
        self.chapter_reviews: dict[int, ChapterReviewContext] = {}

    def _emit(self, event: PipelineEvent) -> None:
        if (
            self._decision_log
            and event.chapter_index is not None
            and event.stage in ("accepted", "kept_original", "translation_failed", "skipped", "attempt_rejected")
        ):
            decision: str = "rejected" if event.stage == "attempt_rejected" else event.stage
            if event.message == "resumed from checkpoint":
                decision = f"resumed {decision}"
            elif event.message == "re-edit rejected":
                decision = f"re-edit failed, retained {decision}"
            self._decision_log.record(event.chapter_index, event.attempt, decision, event.reason)
        if self._on_event is not None:
            self._on_event(event)

    def _check_cancelled(self) -> None:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise PipelineCancelledError("Processing cancelled")

    @staticmethod
    def chapter_range(book: Book, initial: int, final: int) -> range:
        """Return the validated, zero-based range of chapters to process."""
        return validate_chapter_range(len(book.chapters), initial, final)

    def _run_review(self, chapter: Chapter, index: int, attempt: int, total: int) -> ReviewVerdict:
        self._check_cancelled()
        self._emit(
            PipelineEvent(
                stage="reviewing",
                chapter_index=index,
                source_path=chapter.source_path,
                attempt=attempt,
                total=total,
            )
        )
        return self._review.review(chapter)

    def _run_fidelity(self, chapter: Chapter, index: int, attempt: int, total: int) -> FidelityCheck:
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
        return self._review.check_fidelity(chapter)

    def _guard_failure(self, chapter: Chapter, verdict: ReviewVerdict | None = None) -> _EvaluationResult | None:
        if not self._enable_guards:
            return None
        issues = iter_paragraph_guard_issues(
            chapter.paragraphs,
            chapter.corrected,
            intensity=self._intensity,
            glossary=self._glossary,
            learned_glossary=self._learned.relevant("\n".join(chapter.paragraphs)) if self._learned else None,
            mode=self._mode,
            source_language=chapter.source_language,
            target_language=self._target_language,
        )
        repairs: dict[int, str] = {}
        reasons: list[str] = []
        stage = "post-review guard" if verdict is not None else "guard"
        for issue in issues:
            idx, message = issue.paragraph_index, issue.feedback
            reason = issue.reason
            if issue.term:
                origin = "manual" if issue.term in (self._glossary or {}) else "learned"
                reason = f"{origin} glossary required form missing"
            if self._mode != "translation" or idx is None or chapter.corrected == chapter.paragraphs:
                return _EvaluationResult(
                    reason=f"{stage} — {reason}",
                    feedback=message,
                    flagged_paragraphs=[idx] if idx is not None else None,
                    guard_note=message,
                    review_verdict=verdict,
                )
            if issue.term:
                message += " Keep the explicit name. Do not replace it with a pronoun."
            repairs[idx] = f"{repairs[idx]} {message}" if idx in repairs else message
            reasons.append(f"{reason} — paragraph {idx}")
        if not repairs:
            return None
        feedback = " ".join(repairs.values())
        return _EvaluationResult(
            reason=f"{stage} — " + " | ".join(reasons),
            repairs=repairs,
            feedback=feedback,
            flagged_paragraphs=list(repairs),
            guard_note=feedback,
            review_verdict=verdict,
        )

    def _evaluate_attempt(self, chapter: Chapter, index: int, attempt: int, total: int) -> _EvaluationResult:
        self._check_cancelled()
        if len(chapter.corrected) != len(chapter.paragraphs):
            return _EvaluationResult(
                reason=f"editor paragraph count mismatch (expected {len(chapter.paragraphs)}, got {len(chapter.corrected)})",
                feedback="Return one result per input paragraph, using an empty string for a removed watermark.",
            )
        if not all(map(is_xml_text, chapter.corrected)):
            chapter.corrected = []
            return _EvaluationResult(
                reason="editor returned invalid XML characters",
                feedback="Remove invalid XML control characters from the edited text.",
            )
        if not any(paragraph.strip() for paragraph in chapter.corrected):
            return _EvaluationResult(
                reason="editor returned blank text", feedback="Return the chapter text with its original paragraphs."
            )
        if failure := self._guard_failure(chapter):
            return failure

        verdict: ReviewVerdict | None = None
        if self._opinion:
            verdict = self._run_review(chapter, index, attempt, total)
            # Review can reinstate an original that violates the glossary.
            if (self._glossary or self._learned) and (failure := self._guard_failure(chapter, verdict)):
                return failure

        fidelity: FidelityCheck | None = None
        if self._fidelity:
            fidelity = self._run_fidelity(chapter, index, attempt, total)
            if fidelity.has_issues:
                base = fidelity.recommendation or fidelity.issues
                reason = "fidelity — " + (fidelity.issue_type if fidelity.issue_type != "none" else "unspecified issue")
                if fidelity.flagged_paragraphs:
                    indices_str = ", ".join(str(i) for i in fidelity.flagged_paragraphs)
                    return _EvaluationResult(
                        reason=reason,
                        feedback=f"Focus on paragraph(s) {indices_str}: {base}",
                        flagged_paragraphs=list(fidelity.flagged_paragraphs),
                        review_verdict=verdict,
                        fidelity_check=fidelity,
                    )
                return _EvaluationResult(reason=reason, feedback=base, review_verdict=verdict, fidelity_check=fidelity)

        return _EvaluationResult(review_verdict=verdict, fidelity_check=fidelity)

    def _populate_missing_verdicts_for_manual_review(
        self,
        chapter: Chapter,
        index: int,
        total: int,
        last_verdict: ReviewVerdict | None,
        last_fidelity: FidelityCheck | None,
    ) -> tuple[ReviewVerdict | None, FidelityCheck | None]:
        if not (
            (self._on_batch_wait is not None or self._on_chapter_review is not None)
            and len(chapter.corrected) == len(chapter.paragraphs)
            and any(p.strip() for p in chapter.corrected)
        ):
            return last_verdict, last_fidelity
        self._check_cancelled()
        if self._opinion and last_verdict is None:
            last_verdict = self._run_review(chapter, index, 3, total)
        if self._fidelity and last_fidelity is None:
            last_fidelity = self._run_fidelity(chapter, index, 3, total)
        return last_verdict, last_fidelity

    def _edit_candidate(self, chapter: Chapter, evaluation: _EvaluationResult | None) -> None:
        if evaluation is None or evaluation.feedback is None:
            self._correction.correct(chapter)
            return
        last_fidelity = evaluation.fidelity_check
        if isinstance(last_fidelity, ChunkedFidelityCheck):
            self._correction.correct_with_feedback(
                chapter, evaluation.feedback, feedback_by_start=last_fidelity.feedback_by_start
            )
        elif evaluation.repairs:
            self._correction.correct_with_feedback(
                chapter,
                evaluation.feedback,
                feedback_by_start=evaluation.repairs,
                flagged_paragraphs=evaluation.flagged_paragraphs,
                paragraph_only=True,
            )
        elif evaluation.flagged_paragraphs:
            self._correction.correct_with_feedback(
                chapter, evaluation.feedback, flagged_paragraphs=evaluation.flagged_paragraphs
            )
        else:
            self._correction.correct_with_feedback(chapter, evaluation.feedback)

    def _correct_chapter(self, chapter: Chapter, index: int, total: int) -> ReviewDraft:
        self._check_cancelled()
        chapter.corrected = []
        if not chapter.paragraphs:
            return ReviewDraft(outcome="skipped", attempts=0)
        self._emit(
            PipelineEvent(
                stage="editing",
                chapter_index=index,
                source_path=chapter.source_path,
                attempt=1,
                total=total,
            )
        )
        evaluation: _EvaluationResult | None = None
        feedback_history: list[str] = []
        last_guard: str | None = None
        last_verdict: ReviewVerdict | None = None
        last_fidelity: FidelityCheck | None = None
        for attempt in range(3):
            learned = self._learned
            try:
                self._edit_candidate(chapter, evaluation)
                revision = learned.revision if learned else 0
                evaluation = self._evaluate_attempt(chapter, index, attempt + 1, total)
            except OutputLimitError as exc:
                if self._mode != "translation":
                    raise
                chapter.corrected = []
                chapter.proposed_names.clear()
                self._emit(
                    PipelineEvent(
                        stage="attempt_rejected", chapter_index=index, attempt=attempt + 1, total=total, reason=str(exc)
                    )
                )
                logger.error("Chapter %d translation failed. %s", index, exc)
                return ReviewDraft(
                    outcome="translation_failed",
                    attempts=attempt + 1,
                    feedback_history=(*feedback_history, str(exc)),
                    guard_note=str(exc),
                )
            if learned and evaluation.feedback is None and not self._defer_save and self._on_chapter_review is None:
                # Another worker may have settled on a spelling while these checks ran.
                with learned.lock:
                    self._check_cancelled()
                    if learned.revision != revision:
                        evaluation = self._guard_failure(chapter, evaluation.review_verdict) or evaluation
                    if evaluation.feedback is None:
                        learned.learn(chapter.paragraphs, chapter.corrected, chapter.proposed_names)
            last_guard = evaluation.guard_note
            last_verdict = evaluation.review_verdict
            last_fidelity = evaluation.fidelity_check
            if evaluation.feedback is None:
                return ReviewDraft(
                    outcome="accepted",
                    attempts=attempt + 1,
                    feedback_history=tuple(feedback_history),
                    candidate=tuple(chapter.corrected),
                    proposed_names=chapter.proposed_names or None,
                    guard_note=last_guard,
                    review_verdict=last_verdict,
                    fidelity_check=last_fidelity,
                )
            reason = evaluation.reason
            if evaluation.flagged_paragraphs and not evaluation.repairs:
                reason += " — " + ", ".join(f"paragraph {i}" for i in evaluation.flagged_paragraphs)
            elif isinstance(last_fidelity, ChunkedFidelityCheck):
                reason += " — affected chunks start at " + ", ".join(map(str, last_fidelity.feedback_by_start))
            logger.warning("Chapter %02d attempt %d/3 rejected — %s", index, attempt + 1, reason)
            self._emit(
                PipelineEvent(
                    stage="attempt_rejected", chapter_index=index, attempt=attempt + 1, total=total, reason=reason
                )
            )
            feedback_history.append(evaluation.feedback)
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
                        message=evaluation.feedback,
                    )
                )
        if self._mode == "translation":
            logger.error("Chapter %d translation failed after three attempts. Retry required.", index)
        else:
            logger.warning("Keeping original text for chapter %d after three unsuccessful attempts", index)
        last_verdict, last_fidelity = self._populate_missing_verdicts_for_manual_review(
            chapter, index, total, last_verdict, last_fidelity
        )
        last_candidate = tuple(chapter.corrected)
        chapter.proposed_names.clear()
        chapter.corrected = []
        return ReviewDraft(
            outcome="translation_failed" if self._mode == "translation" else "kept_original",
            attempts=3,
            feedback_history=tuple(feedback_history),
            candidate=last_candidate,
            guard_note=last_guard,
            review_verdict=last_verdict,
            fidelity_check=last_fidelity,
        )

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

    def _record_review_context(self, book: Book, idx: int, res: ReviewDraft) -> None:
        chapter = book.chapters[idx]
        if not chapter.paragraphs:
            return
        aligned_edited = res.candidate if len(res.candidate) == len(chapter.paragraphs) else tuple(chapter.paragraphs)
        ctx = ChapterReviewContext(
            chapter_index=idx,
            source_path=chapter.source_path,
            originals=tuple(chapter.paragraphs),
            edited=aligned_edited,
            guard_note=res.guard_note,
            review_verdict=res.review_verdict,
            fidelity_check=res.fidelity_check,
            auto_outcome=res.outcome,
        )
        self.chapter_reviews[idx] = ctx
        if self._on_chapter_ready is not None:
            self._on_chapter_ready(ctx)

    def _resume_from_checkpoint(
        self,
        book: Book,
        indices: Sequence[int],
        total: int,
        chapter_reports: dict[int, ChapterReport],
        attempt_outcomes: dict[int, ReviewDraft],
    ) -> tuple[CheckpointStore, list[int], int]:
        store = self._review_checkpoint
        if store is None:
            dest = self._repo.output_path(book, self._output_dir)
            source_hash = file_sha256(Path(book.source_epub)) if book.source_epub else ""
            store = CheckpointStore.load(checkpoint_path(dest), source_hash, settings_hash=self._settings_hash)
        remaining: list[int] = []
        completed = 0
        for idx in indices:
            chapter = book.chapters[idx]
            if self._review_checkpoint is not None:
                draft = store.reviews.get(idx)
                if draft is None:
                    remaining.append(idx)
                    continue
                restored = store.decisions.get(idx)
                if restored is None:
                    restored = list(draft.candidate) if draft.outcome == "accepted" else []
                res = draft
                chapter.proposed_names = dict(draft.proposed_names or {})
            elif idx in store.chapters:
                restored = store.chapters[idx]
                if self._mode == "translation" and chapter.paragraphs and not restored:
                    # An interrupted translation never completed this chapter in the target language.
                    remaining.append(idx)
                    continue
                outcome: ChapterOutcome = (
                    "skipped" if not chapter.paragraphs else "accepted" if restored else "kept_original"
                )
                res = ReviewDraft(
                    outcome=outcome, attempts=0, candidate=tuple(restored) if restored else tuple(chapter.paragraphs)
                )
            else:
                remaining.append(idx)
                continue
            if restored and len(restored) != len(chapter.paragraphs):
                remaining.append(idx)
                continue
            chapter.corrected = list(restored)
            chapter_reports[idx] = self._chapter_report(chapter, idx, res.outcome, res.attempts, res.feedback_history)
            attempt_outcomes[idx] = res
        if self._incremental and attempt_outcomes:
            self._publish(book, list(attempt_outcomes))
        for idx, res in attempt_outcomes.items():
            chapter = book.chapters[idx]
            completed += 1
            self._record_review_context(book, idx, res)
            self._emit(
                PipelineEvent(
                    stage=res.outcome,
                    chapter_index=idx,
                    source_path=chapter.source_path,
                    attempt=0,
                    completed=completed,
                    total=total,
                    elapsed=0.0,
                    tokens_per_sec=0.0,
                    message="resumed from checkpoint",
                )
            )
        return store, remaining, completed

    def _run_batch(
        self,
        book: Book,
        batch: list[int],
        total: int,
        start: float,
        completed: int,
        completed_tokens: int,
        store: CheckpointStore | None,
        chapter_reports: dict[int, ChapterReport],
        attempt_outcomes: dict[int, ReviewDraft],
    ) -> tuple[int, int]:
        self._check_cancelled()
        executor = ThreadPoolExecutor(max_workers=self._max_workers)
        waiting = deque(batch)
        futures: dict[Future[ReviewDraft], tuple[int, Chapter]] = {}
        try:
            while True:
                self._check_cancelled()
                # Reserve the next free worker for a requested re-edit, even on very long books.
                while len(futures) < self._max_workers:
                    retry = None
                    if self._reedit_requests is not None:
                        with suppress(Empty):
                            retry = self._reedit_requests.get_nowait()
                    if retry is not None:
                        if retry not in self.chapter_reviews or any(i == retry for i, _ in futures.values()):
                            continue
                        index = retry
                        # Keep the accepted chapter intact until a replacement passes.
                        candidate = copy(book.chapters[index])
                        candidate.proposed_names = {}
                    elif waiting:
                        index = waiting.popleft()
                        candidate = book.chapters[index]
                    else:
                        break
                    futures[executor.submit(self._correct_chapter, candidate, index, total)] = index, candidate
                if not futures:
                    break
                done, _ = wait(futures, timeout=0.1, return_when=FIRST_COMPLETED)
                for future in done:
                    res = future.result()
                    index, candidate = futures.pop(future)
                    chapter = book.chapters[index]
                    reediting = candidate is not chapter
                    if reediting:
                        if res.outcome != "accepted":
                            previous = attempt_outcomes[index]
                            self._emit(
                                PipelineEvent(
                                    stage=previous.outcome,
                                    chapter_index=index,
                                    attempt=res.attempts,
                                    completed=completed,
                                    total=total,
                                    message="re-edit rejected",
                                )
                            )
                            continue
                        chapter.corrected = candidate.corrected
                        chapter.proposed_names = candidate.proposed_names
                    attempt_outcomes[index] = res
                    chapter_reports[index] = self._chapter_report(
                        chapter, index, res.outcome, res.attempts, res.feedback_history
                    )
                    if self._review_checkpoint is not None:
                        self._review_checkpoint.record_review(index, res)
                    elif res.outcome == "translation_failed":
                        if self._fresh_copy:
                            self._pending_notices.add(index)
                    else:
                        self._pending_notices.discard(index)
                        if store is not None:
                            store.record(index, chapter.corrected)
                    if self._incremental:
                        if res.outcome != "translation_failed":
                            self._publish(book, [index])
                        elif self._published and self._pending_notices:
                            self._publish(book, [])
                    self._record_review_context(book, index, res)
                    if not reediting:
                        completed += 1
                    completed_tokens += estimate_tokens("\n\n".join(chapter.paragraphs))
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
                            stage=res.outcome,
                            chapter_index=index,
                            source_path=chapter.source_path,
                            attempt=res.attempts,
                            completed=completed,
                            total=total,
                            elapsed=elapsed,
                            tokens_per_sec=tok_per_sec,
                        )
                    )
                self._check_cancelled()
            executor.shutdown(wait=True)
        except RequestCancelledError as exc:
            for future in futures:
                future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            self._emit(PipelineEvent(stage="cancelled", total=total, elapsed=time.perf_counter() - start))
            if isinstance(exc, PipelineCancelledError):
                raise
            raise PipelineCancelledError("Processing cancelled") from exc
        except BaseException:
            for future in futures:
                future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        return completed, completed_tokens

    def _apply_manual_reviews(
        self,
        book: Book,
        indices: Sequence[int],
        total: int,
        start: float,
        chapter_reports: dict[int, ChapterReport],
        attempt_outcomes: dict[int, ReviewDraft],
    ) -> None:
        if self._on_chapter_review is None:
            return
        for idx in indices:
            if idx not in self.chapter_reviews:
                continue
            chapter = book.chapters[idx]
            res = attempt_outcomes.get(idx, ReviewDraft(outcome="kept_original", attempts=0))
            decision = self._on_chapter_review(self.chapter_reviews[idx])
            if decision is None:
                self._emit(PipelineEvent(stage="cancelled", total=total, elapsed=time.perf_counter() - start))
                raise PipelineCancelledError("Manual review cancelled")
            if decision == chapter.paragraphs:
                chapter.corrected = []
                final_outcome: ChapterOutcome = "kept_original"
            else:
                chapter.corrected = list(decision)
                final_outcome = "accepted"
            chapter_reports[idx] = self._chapter_report(chapter, idx, final_outcome, res.attempts, res.feedback_history)
            self._emit(
                PipelineEvent(
                    stage=final_outcome,
                    chapter_index=idx,
                    source_path=chapter.source_path,
                    attempt=res.attempts,
                    completed=total,
                    total=total,
                    elapsed=time.perf_counter() - start,
                )
            )

    def _publish(self, book: Book, indices: Sequence[int], *, final: bool = False) -> None:
        """Only the coordinator publishes. Subsequent writes build on the last complete EPUB."""
        self._check_cancelled()
        if (
            self._fresh_copy
            and not final
            and not self._published
            and not any(book.chapters[i].corrected for i in indices)
        ):
            # Unedited chapters already have their original bytes in a fresh copy.
            return
        fresh = self._fresh_copy and not self._published
        if self._bilingual or self._target_language_metadata or self._pending_notices:
            self._repo.replace_chapters(
                book,
                indices,
                self._output_dir,
                fresh_copy=fresh,
                bilingual=self._bilingual,
                target_language=self._target_language_metadata,
                pending_translations=self._pending_notices.copy(),
            )
        else:
            self._repo.replace_chapters(book, indices, self._output_dir, fresh_copy=fresh)
        self._pending_notices.clear()
        self._published = True

    def run(self, book: Book, initial: int = 0, final: int = 0, *, excluded: Collection[int] = ()) -> None:
        """Process the selected range using the configured publication policy."""
        indices = select_chapters(len(book.chapters), initial, final, excluded)
        self._published = False
        self._pending_notices.clear()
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
        attempt_outcomes: dict[int, ReviewDraft] = {}
        self.chapter_reviews = {}

        if self._resume or self._review_checkpoint is not None:
            store, pending_indices, completed = self._resume_from_checkpoint(
                book, indices, total, chapter_reports, attempt_outcomes
            )

        if self._review_checkpoint is not None and self._on_batch_wait is not None:
            restored = [idx for idx in self.chapter_reviews if idx not in self._review_checkpoint.decisions]
            if restored and not self._on_batch_wait(restored):
                raise PipelineCancelledError("Manual review cancelled")

        batches = (
            [pending_indices[i : i + self._max_workers] for i in range(0, len(pending_indices), self._max_workers)]
            if self._on_batch_wait is not None
            else ([pending_indices] if pending_indices else [])
        )

        for batch in batches:
            completed, completed_tokens = self._run_batch(
                book, batch, total, start, completed, completed_tokens, store, chapter_reports, attempt_outcomes
            )
            if self._on_batch_wait is not None:
                reviewable = [idx for idx in batch if idx in self.chapter_reviews]
                if reviewable and not self._on_batch_wait(reviewable):
                    self._emit(PipelineEvent(stage="cancelled", total=total, elapsed=time.perf_counter() - start))
                    raise PipelineCancelledError("Manual review cancelled")

        self._check_cancelled()
        if self._on_chapter_review is not None:
            self._apply_manual_reviews(book, indices, total, start, chapter_reports, attempt_outcomes)
        elif self._on_batch_wait is not None:
            # The console publishes decisions during each pause, including any restored decisions.
            for idx in self.chapter_reviews:
                chapter = book.chapters[idx]
                draft = attempt_outcomes[idx]
                changed = chapter.corrected and chapter.corrected != chapter.paragraphs
                chapter_reports[idx] = self._chapter_report(
                    chapter, idx, "accepted" if changed else "kept_original", draft.attempts, draft.feedback_history
                )

        self._check_cancelled()
        elapsed = time.perf_counter() - start
        failed = {i for i, report in chapter_reports.items() if report.status == "translation_failed"}
        if not self._defer_save:
            if not self._published and (not failed or any(r.status == "accepted" for r in chapter_reports.values())):
                self._emit(PipelineEvent(stage="saving", completed=total, total=total, elapsed=elapsed))
                self._publish(book, [i for i in indices if i not in failed] if failed else indices, final=True)
            if store is not None and not failed:
                store.clear(indices)
        total_elapsed = time.perf_counter() - start
        self.last_report = RunReport(
            book_name=book_name,
            elapsed_seconds=total_elapsed,
            chapters=tuple(chapter_reports[i] for i in indices if i in chapter_reports),
        )
        if not self._defer_save and not failed:
            self._emit(PipelineEvent(stage="saved", completed=total, total=total, elapsed=total_elapsed))
