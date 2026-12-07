"""High-level services for chapter correction and review."""

import logging
import random

from stet.chunking import chunk_paragraphs
from stet.domain import Chapter
from stet.llm import LLMClient
from stet.models import FidelityCheck, ReviewVerdict

logger = logging.getLogger(__name__)


class CorrectionService:
    """Applies LLM correction to a chapter."""

    def __init__(self, llm: LLMClient, *, max_chunk_tokens: int | None = None) -> None:
        """Initialize with an LLM client and optional token-based chapter chunking."""
        self._llm = llm
        self._max_chunk_tokens = max_chunk_tokens

    def _chunks(self, chapter: Chapter) -> list[list[str]]:
        if self._max_chunk_tokens is None or not chapter.paragraphs:
            return [chapter.paragraphs]
        return chunk_paragraphs(chapter.paragraphs, max_tokens=self._max_chunk_tokens)

    def correct(self, chapter: Chapter) -> None:
        """Correct a chapter in-place using the LLM."""
        logger.debug("Correcting chapter %s (%d paragraphs)", chapter.source_path, len(chapter.paragraphs))
        chunks = self._chunks(chapter)
        if len(chunks) == 1:
            chapter.corrected = self._llm.correct("\n\n".join(chunks[0]))
        else:
            merged: list[str] = []
            for chunk in chunks:
                merged.extend(self._llm.correct("\n\n".join(chunk)))
            chapter.corrected = merged
        logger.debug("Correction produced %d paragraph(s)", len(chapter.corrected))

    def correct_with_feedback(self, chapter: Chapter, feedback: str) -> None:
        """Apply reviewer feedback using the editor model."""
        chunks = self._chunks(chapter)
        if len(chunks) == 1:
            original = "\n\n".join(chunks[0])
            chapter.corrected = self._llm.correct_with_feedback(original, feedback)
        else:
            merged: list[str] = []
            for chunk in chunks:
                merged.extend(self._llm.correct_with_feedback("\n\n".join(chunk), feedback))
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
    ) -> None:
        """Initialize with separate LLM clients for review and fidelity."""
        self._reviewer_llm = reviewer_llm
        self._fidelity_llm = fidelity_llm or reviewer_llm
        self._randomize_order = randomize_order
        self._rng = rng or random.Random()

    def review(self, chapter: Chapter) -> ReviewVerdict:
        """Review a chapter and return a verdict (TEXT_A = original, TEXT_B = edited)."""
        text_a = "\n\n".join(chapter.paragraphs)
        text_b = "\n\n".join(chapter.corrected)
        logger.debug("Reviewing chapter %s", chapter.source_path)
        if self._randomize_order and self._rng.random() < 0.5:
            verdict = self._reviewer_llm.review(text_b, text_a)
            return ReviewVerdict(
                text_a_quality=verdict.text_b_quality,
                text_b_quality=verdict.text_a_quality,
                comparison=verdict.comparison,
                better="TEXT_B" if verdict.better == "TEXT_A" else "TEXT_A",
                reasoning=verdict.reasoning,
                recommendation=verdict.recommendation,
            )
        return self._reviewer_llm.review(text_a, text_b)

    def check_fidelity(self, chapter: Chapter) -> FidelityCheck:
        """Check a corrected chapter for factual fidelity against the original."""
        original = "\n\n".join(chapter.paragraphs)
        corrected = "\n\n".join(chapter.corrected)
        logger.debug("Checking fidelity for chapter %s", chapter.source_path)
        return self._fidelity_llm.check_fidelity(original, corrected)
