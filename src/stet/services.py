"""High-level services for chapter correction and review."""

import logging
import random
import re
import threading
from collections.abc import Callable

from stet.chunking import chunk_paragraph_ranges, format_chunk_with_context
from stet.domain import Chapter
from stet.guards import contains_term
from stet.llm import LLMClient, ParagraphEditor, RequestCancelledError
from stet.models import FidelityCheck, NamedChapter, ReviewVerdict

logger = logging.getLogger(__name__)

type ParagraphProgress = Callable[[Chapter, int, tuple[str, ...]], None]

_TEXT_LABEL_RE = re.compile(r"\b(TEXT)([ _])([AB])\b", re.IGNORECASE)
_GLOBAL_PARA_PREFIX_RE = re.compile(r"^Focus on paragraph\(s\)\s+[0-9,\s]+:\s*", re.IGNORECASE)
_GLOBAL_PARA_REF_RE = re.compile(r"\b(paragraph)\s+(\d+)\b", re.IGNORECASE)


def _raise_if_cancelled(cancel_event: threading.Event | None) -> None:
    """Raise when a cooperative cancellation has been requested."""
    if cancel_event is not None and cancel_event.is_set():
        raise RequestCancelledError("Processing cancelled")


def _swap_text_labels(text: str) -> str:
    """Swap TEXT A / TEXT B references after reversing review input order."""

    def _replace(match: re.Match[str]) -> str:
        prefix, sep, label = match.group(1), match.group(2), match.group(3)
        swapped = ("B" if label == "A" else "A") if label.isupper() else ("b" if label == "a" else "a")
        return f"{prefix}{sep}{swapped}"

    return _TEXT_LABEL_RE.sub(_replace, text)


def _localize_chunk_feedback(feedback: str, start: int, end: int, local_flagged: list[int]) -> str:
    """Rewrite chapter-global paragraph indices in *feedback* into chunk-local indices."""
    cleaned = _GLOBAL_PARA_PREFIX_RE.sub("", feedback)
    rewrote = False

    def _replace_para(match: re.Match[str]) -> str:
        nonlocal rewrote
        word, num = match.group(1), int(match.group(2))
        if start <= num < end:
            rewrote = True
            return f"{word} {num - start}"
        return f"{word} outside this chunk"

    localized = _GLOBAL_PARA_REF_RE.sub(_replace_para, cleaned)
    if local_flagged and not rewrote:
        local_str = ", ".join(str(i) for i in local_flagged)
        return f"Focus on paragraph(s) {local_str}: {localized}"
    return localized


class ChunkedFidelityCheck(FidelityCheck):
    """Keep local advice beside the global summary without changing the provider schema."""

    feedback_by_start: dict[int, str]


class CorrectionService:
    """Applies LLM correction to a chapter."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        max_chunk_tokens: int | None = None,
        chunk_overlap: int = 0,
        initial_feedback: str = "",
        cancel_event: threading.Event | None = None,
        on_progress: ParagraphProgress | None = None,
    ) -> None:
        """Initialize with an LLM client and optional token-based chapter chunking."""
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be 0 or greater")
        self._llm = llm
        self._max_chunk_tokens = max_chunk_tokens
        self._chunk_overlap = chunk_overlap
        self._initial_feedback = initial_feedback
        self._on_progress = on_progress
        self._cancel_event = cancel_event

    def _chunk_ranges(self, chapter: Chapter) -> list[tuple[int, int]]:
        if not chapter.paragraphs:
            return []
        if self._max_chunk_tokens is None:
            return [(0, len(chapter.paragraphs))]
        return chunk_paragraph_ranges(chapter.paragraphs, max_tokens=self._max_chunk_tokens)

    def _edit_chunk(
        self, paragraphs: list[str], start: int, end: int, feedback: str | None
    ) -> list[str] | NamedChapter:
        chunk = paragraphs[start:end]
        previous = paragraphs[max(0, start - self._chunk_overlap) : start]
        if isinstance(self._llm, ParagraphEditor):
            return self._llm.edit_paragraphs(chunk, previous, feedback)
        text = format_chunk_with_context(chunk, previous)
        return self._llm.correct(text) if feedback is None else self._llm.correct_with_feedback(text, feedback)

    def correct(self, chapter: Chapter) -> None:
        """Correct a chapter in-place using the LLM."""
        self._edit(chapter, self._initial_feedback or None)

    def correct_with_feedback(
        self,
        chapter: Chapter,
        feedback: str,
        *,
        flagged_paragraphs: list[int] | None = None,
        feedback_by_start: dict[int, str] | None = None,
        paragraph_only: bool = False,
    ) -> None:
        """Re-edit failed ranges, retaining feedback in the coordinate system of its request."""
        self._edit(chapter, feedback, flagged_paragraphs, feedback_by_start, paragraph_only)

    def _edit(
        self,
        chapter: Chapter,
        feedback: str | None,
        flagged_paragraphs: list[int] | None = None,
        feedback_by_start: dict[int, str] | None = None,
        paragraph_only: bool = False,
    ) -> None:
        ranges = self._chunk_ranges(chapter) or [(0, 0)]
        flagged = {i for i in flagged_paragraphs or [] if 0 <= i < len(chapter.paragraphs)}
        aligned = len(chapter.corrected) == len(chapter.paragraphs)
        if paragraph_only and flagged and aligned:
            # Split out every rejected paragraph and reuse the intervals between them.
            boundaries = sorted({0, len(chapter.paragraphs), *flagged, *(i + 1 for i in flagged)})
            ranges = list(zip(boundaries[:-1], boundaries[1:], strict=True))
        merged: list[str] = []
        old_names, chapter.proposed_names = chapter.proposed_names, {}
        for start, end in ranges:
            _raise_if_cancelled(self._cancel_event)
            note = feedback
            reuse = False
            if feedback_by_start is not None:
                reuse = aligned and start not in feedback_by_start
                note = feedback_by_start.get(start, feedback)
                if paragraph_only and not reuse and note:
                    note = _localize_chunk_feedback(note, start, end, [0])
            elif feedback is not None and len(ranges) > 1:
                local = sorted(i - start for i in flagged if start <= i < end)
                reuse = aligned and bool(flagged) and not local
                note = _localize_chunk_feedback(feedback, start, end, local)
            if reuse:
                merged.extend(chapter.corrected[start:end])
                source = "\n".join(chapter.paragraphs[start:end])
                for name, target in old_names.items():
                    if contains_term(source, name):
                        chapter.proposed_names.setdefault(name, target)
                continue
            response = self._edit_chunk(chapter.paragraphs, start, end, note)
            result = response.paragraphs if isinstance(response, NamedChapter) else response
            if len(result) == end - start:
                if isinstance(response, NamedChapter):
                    for entry in response.names:
                        chapter.proposed_names[entry.source.strip()] = entry.target.strip()
                if self._on_progress is not None:
                    self._on_progress(chapter, start, tuple(result))
            elif len(ranges) > 1:
                # A later chunk cannot compensate for a missing paragraph here.
                chapter.corrected = []
                return
            merged.extend(result)
        chapter.corrected = merged


class ReviewService:
    """Reviews a corrected chapter paragraph by paragraph and checks fidelity against the original."""

    def __init__(
        self,
        reviewer_llm: LLMClient,
        fidelity_llm: LLMClient | None = None,
        *,
        randomize_order: bool = False,
        rng: random.Random | None = None,
        max_chunk_tokens: int | None = None,
        cancel_event: threading.Event | None = None,
        on_progress: ParagraphProgress | None = None,
    ) -> None:
        """Initialize with separate LLM clients for review and fidelity."""
        self._reviewer_llm = reviewer_llm
        self._on_progress = on_progress
        self._fidelity_llm = fidelity_llm or reviewer_llm
        self._randomize_order = randomize_order
        self._rng = rng or random.Random()
        self._max_chunk_tokens = max_chunk_tokens
        self._cancel_event = cancel_event

    def _chunk_ranges(self, chapter: Chapter) -> list[tuple[int, int]] | None:
        if (
            self._max_chunk_tokens is None
            or not chapter.paragraphs
            or len(chapter.paragraphs) != len(chapter.corrected)
        ):
            return None
        ranges = chunk_paragraph_ranges(chapter.paragraphs, max_tokens=self._max_chunk_tokens)
        return ranges if len(ranges) > 1 else None

    def _review_pair(self, text_a: str, text_b: str) -> ReviewVerdict:
        if self._randomize_order and self._rng.random() < 0.5:
            verdict = self._reviewer_llm.review(text_b, text_a)
            return ReviewVerdict(
                text_a_quality=verdict.text_b_quality,
                text_b_quality=verdict.text_a_quality,
                comparison=_swap_text_labels(verdict.comparison),
                better="TEXT_B" if verdict.better == "TEXT_A" else "TEXT_A",
                reasoning=_swap_text_labels(verdict.reasoning),
                recommendation=_swap_text_labels(verdict.recommendation),
            )
        return self._reviewer_llm.review(text_a, text_b)

    def review(self, chapter: Chapter) -> ReviewVerdict:
        """Review each changed paragraph independently and select the better version into *chapter.corrected*.

        TEXT_A is the original paragraph and TEXT_B is the edited paragraph.
        """
        _raise_if_cancelled(self._cancel_event)
        logger.debug("Reviewing chapter %s paragraph by paragraph", chapter.source_path)
        if not chapter.paragraphs or len(chapter.paragraphs) != len(chapter.corrected):
            return self._review_pair("\n\n".join(chapter.paragraphs), "\n\n".join(chapter.corrected))

        selected: list[str] = []
        verdicts: list[ReviewVerdict] = []
        edited_wins = 0
        original_wins = 0

        for orig, edited in zip(chapter.paragraphs, chapter.corrected, strict=True):
            if orig == edited or not edited.strip():
                selected.append(edited)
            else:
                _raise_if_cancelled(self._cancel_event)
                verdict = self._review_pair(orig, edited)
                verdicts.append(verdict)
                if verdict.better == "TEXT_B":
                    selected.append(edited)
                    edited_wins += 1
                else:
                    selected.append(orig)
                    original_wins += 1
            if self._on_progress is not None:
                self._on_progress(chapter, len(selected) - 1, (selected[-1],))

        chapter.corrected = selected

        if not verdicts:
            return ReviewVerdict(
                text_a_quality="Unchanged",
                text_b_quality="Unchanged",
                comparison="No changed paragraphs required review.",
                better="TEXT_B",
                reasoning="All paragraphs matched the original or were removed watermarks.",
                recommendation="",
            )
        if len(verdicts) == 1:
            return verdicts[0]

        reviewed = len(verdicts)
        first_rec = next((v.recommendation for v in verdicts if v.better == "TEXT_A" and v.recommendation), "")
        return ReviewVerdict(
            text_a_quality=f"Preferred on {original_wins}/{reviewed} reviewed paragraph(s).",
            text_b_quality=f"Preferred on {edited_wins}/{reviewed} reviewed paragraph(s).",
            comparison=(
                f"Selected {edited_wins} edited and kept {original_wins} original "
                f"across {reviewed} reviewed paragraph(s)."
            ),
            better="TEXT_B" if edited_wins > 0 else "TEXT_A",
            reasoning=(
                f"Independent paragraph-by-paragraph selection chose {edited_wins}/{reviewed} edited paragraph(s)."
            ),
            recommendation=first_rec,
        )

    def check_fidelity(self, chapter: Chapter) -> FidelityCheck:
        """Check a corrected chapter for factual fidelity against the original, aggregating across chunks."""
        _raise_if_cancelled(self._cancel_event)
        logger.debug("Checking fidelity for chapter %s", chapter.source_path)
        ranges = self._chunk_ranges(chapter)
        if ranges is None:
            return self._fidelity_llm.check_fidelity("\n\n".join(chapter.paragraphs), "\n\n".join(chapter.corrected))

        last_ok: FidelityCheck | None = None
        first_issue: FidelityCheck | None = None
        all_flagged: list[int] = []
        issue_notes: list[str] = []
        recommendations: list[str] = []
        feedback_by_start: dict[int, str] = {}

        for start, end in ranges:
            _raise_if_cancelled(self._cancel_event)
            chunk_len = end - start
            result = self._fidelity_llm.check_fidelity(
                "\n\n".join(chapter.paragraphs[start:end]),
                "\n\n".join(chapter.corrected[start:end]),
            )
            if result.has_issues:
                if first_issue is None:
                    first_issue = result
                local = sorted({i for i in result.flagged_paragraphs if 0 <= i < chunk_len})
                all_flagged.extend(start + i for i in local)
                note = result.recommendation or result.issues
                if local:
                    note = f"Focus on paragraph(s) {', '.join(map(str, local))}: {note}"
                feedback_by_start[start] = note
                if result.issues and result.issues not in issue_notes:
                    issue_notes.append(result.issues)
                if result.recommendation and result.recommendation not in recommendations:
                    recommendations.append(result.recommendation)
            else:
                last_ok = result

        if first_issue is not None:
            return ChunkedFidelityCheck(
                feedback_by_start=feedback_by_start,
                has_issues=True,
                issues="; ".join(issue_notes) if issue_notes else first_issue.issues,
                recommendation="; ".join(recommendations) if recommendations else first_issue.recommendation,
                issue_type=first_issue.issue_type,
                flagged_paragraphs=sorted(set(all_flagged)),
            )
        if last_ok is None:
            return FidelityCheck(has_issues=False, issues="", recommendation="")
        return last_ok
