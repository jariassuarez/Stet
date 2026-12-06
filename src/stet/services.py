"""High-level services for chapter correction and review."""

import logging

from stet.domain import Chapter
from stet.llm import LLMClient
from stet.models import FidelityCheck, ReviewVerdict

logger = logging.getLogger(__name__)


class CorrectionService:
    """Applies LLM correction to a chapter."""

    def __init__(self, llm: LLMClient) -> None:
        """Initialize with an LLM client."""
        self._llm = llm

    def correct(self, chapter: Chapter) -> None:
        """Correct a chapter in-place using the LLM."""
        logger.debug("Correcting chapter %s (%d paragraphs)", chapter.source_path, len(chapter.paragraphs))
        chapter.corrected = self._llm.correct("\n\n".join(chapter.paragraphs))
        logger.debug("Correction produced %d paragraph(s)", len(chapter.corrected))

    def correct_with_feedback(self, chapter: Chapter, feedback: str) -> None:
        """Apply reviewer feedback using the editor model."""
        original = "\n\n".join(chapter.paragraphs)
        chapter.corrected = self._llm.correct_with_feedback(original, feedback)


class ReviewService:
    """Reviews a corrected chapter against the original."""

    def __init__(self, reviewer_llm: LLMClient, fidelity_llm: LLMClient | None = None) -> None:
        """Initialize with separate LLM clients for review and fidelity."""
        self._reviewer_llm = reviewer_llm
        self._fidelity_llm = fidelity_llm or reviewer_llm

    def review(self, chapter: Chapter) -> ReviewVerdict:
        """Review a chapter and return a verdict."""
        text_a = "\n\n".join(chapter.paragraphs)
        text_b = "\n\n".join(chapter.corrected)
        logger.debug("Reviewing chapter %s", chapter.source_path)
        return self._reviewer_llm.review(text_a, text_b)

    def check_fidelity(self, chapter: Chapter) -> FidelityCheck:
        """Check a corrected chapter for factual fidelity against the original."""
        original = "\n\n".join(chapter.paragraphs)
        corrected = "\n\n".join(chapter.corrected)
        logger.debug("Checking fidelity for chapter %s", chapter.source_path)
        return self._fidelity_llm.check_fidelity(original, corrected)
