"""High-level services for chapter correction and review."""

import logging
import random
import re

from stet.chunking import chunk_paragraph_ranges, format_chunk_with_context
from stet.domain import Chapter
from stet.llm import LLMClient
from stet.models import FidelityCheck, ReviewVerdict

logger = logging.getLogger(__name__)

_TEXT_LABEL_RE = re.compile(r"\b(TEXT)([ _])([AB])\b", re.IGNORECASE)


def _swap_text_labels(text: str) -> str:
    """Swap TEXT A / TEXT B references after reversing review input order."""

    def _replace(match: re.Match[str]) -> str:
        prefix, sep, label = match.group(1), match.group(2), match.group(3)
        swapped = ("B" if label == "A" else "A") if label.isupper() else ("b" if label == "a" else "a")
        return f"{prefix}{sep}{swapped}"

    return _TEXT_LABEL_RE.sub(_replace, text)


class CorrectionService:
    """Applies LLM correction to a chapter."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        max_chunk_tokens: int | None = None,
        chunk_overlap: int = 0,
    ) -> None:
        """Initialize with an LLM client and optional token-based chapter chunking."""
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be 0 or greater")
        self._llm = llm
        self._max_chunk_tokens = max_chunk_tokens
        self._chunk_overlap = chunk_overlap

    def _chunk_ranges(self, chapter: Chapter) -> list[tuple[int, int]]:
        if not chapter.paragraphs:
            return []
        if self._max_chunk_tokens is None:
            return [(0, len(chapter.paragraphs))]
        return chunk_paragraph_ranges(chapter.paragraphs, max_tokens=self._max_chunk_tokens)

    def _format_chunk(self, paragraphs: list[str], start: int, end: int) -> str:
        chunk = paragraphs[start:end]
        if self._chunk_overlap <= 0 or start == 0:
            return "\n\n".join(chunk)
        prev_start = max(0, start - self._chunk_overlap)
        return format_chunk_with_context(chunk, paragraphs[prev_start:start])

    def correct(self, chapter: Chapter) -> None:
        """Correct a chapter in-place using the LLM."""
        logger.debug("Correcting chapter %s (%d paragraphs)", chapter.source_path, len(chapter.paragraphs))
        ranges = self._chunk_ranges(chapter)
        if not ranges:
            chapter.corrected = self._llm.correct("")
        elif len(ranges) == 1:
            start, end = ranges[0]
            chapter.corrected = self._llm.correct("\n\n".join(chapter.paragraphs[start:end]))
        else:
            merged: list[str] = []
            for start, end in ranges:
                merged.extend(self._llm.correct(self._format_chunk(chapter.paragraphs, start, end)))
            chapter.corrected = merged
        logger.debug("Correction produced %d paragraph(s)", len(chapter.corrected))

    def correct_with_feedback(
        self,
        chapter: Chapter,
        feedback: str,
        *,
        flagged_paragraphs: list[int] | None = None,
    ) -> None:
        """Apply reviewer feedback using the editor model, re-editing only flagged chunks when possible."""
        ranges = self._chunk_ranges(chapter)
        if not ranges:
            chapter.corrected = self._llm.correct_with_feedback("", feedback)
            return
        if len(ranges) == 1:
            start, end = ranges[0]
            original = "\n\n".join(chapter.paragraphs[start:end])
            chapter.corrected = self._llm.correct_with_feedback(original, feedback)
            return

        flagged = set(flagged_paragraphs) if flagged_paragraphs else set()
        can_target = bool(flagged) and len(chapter.corrected) == len(chapter.paragraphs)
        merged: list[str] = []
        for start, end in ranges:
            if can_target and not any(start <= idx < end for idx in flagged):
                merged.extend(chapter.corrected[start:end])
            else:
                local_flagged = sorted(idx - start for idx in flagged if start <= idx < end)
                chunk_feedback = feedback
                if start > 0 and (end - start) > 1 and local_flagged:
                    local_str = ", ".join(str(i) for i in local_flagged)
                    chunk_feedback = f"(In this chunk, focus on 0-based paragraph(s) {local_str}.) {feedback}"
                merged.extend(
                    self._llm.correct_with_feedback(self._format_chunk(chapter.paragraphs, start, end), chunk_feedback)
                )
        chapter.corrected = merged


class ReviewService:
    """Reviews a corrected chapter against the original."""

    def __init__(
        self,
        reviewer_llm: LLMClient,
        fidelity_llm: LLMClient | None = None,
        *,
        randomize_order: bool = False,
        rng: random.Random | None = None,
        max_chunk_tokens: int | None = None,
    ) -> None:
        """Initialize with separate LLM clients for review and fidelity."""
        self._reviewer_llm = reviewer_llm
        self._fidelity_llm = fidelity_llm or reviewer_llm
        self._randomize_order = randomize_order
        self._rng = rng or random.Random()
        self._max_chunk_tokens = max_chunk_tokens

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
        """Review a chapter and return a verdict (TEXT_A = original, TEXT_B = edited)."""
        logger.debug("Reviewing chapter %s", chapter.source_path)
        ranges = self._chunk_ranges(chapter)
        if ranges is None:
            return self._review_pair("\n\n".join(chapter.paragraphs), "\n\n".join(chapter.corrected))

        last_verdict: ReviewVerdict | None = None
        for start, end in ranges:
            verdict = self._review_pair(
                "\n\n".join(chapter.paragraphs[start:end]),
                "\n\n".join(chapter.corrected[start:end]),
            )
            if verdict.better == "TEXT_A":
                return verdict
            last_verdict = verdict
        assert last_verdict is not None
        return last_verdict

    def check_fidelity(self, chapter: Chapter) -> FidelityCheck:
        """Check a corrected chapter for factual fidelity against the original."""
        logger.debug("Checking fidelity for chapter %s", chapter.source_path)
        ranges = self._chunk_ranges(chapter)
        if ranges is None:
            return self._fidelity_llm.check_fidelity("\n\n".join(chapter.paragraphs), "\n\n".join(chapter.corrected))

        last_check: FidelityCheck | None = None
        for start, end in ranges:
            chunk_len = end - start
            result = self._fidelity_llm.check_fidelity(
                "\n\n".join(chapter.paragraphs[start:end]),
                "\n\n".join(chapter.corrected[start:end]),
            )
            if result.has_issues:
                global_flagged = [start + i for i in result.flagged_paragraphs if 0 <= i < chunk_len]
                return FidelityCheck(
                    has_issues=True,
                    issues=result.issues,
                    recommendation=result.recommendation,
                    issue_type=result.issue_type,
                    flagged_paragraphs=global_flagged,
                )
            last_check = result
        assert last_check is not None
        return last_check
