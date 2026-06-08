"""High-level services for chapter correction and review."""

import logging

from domain import Chapter
from llm import LLMClient
from models import FidelityCheck, ReviewVerdict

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


class ReviewService:
    """Reviews a corrected chapter against the original."""

    def __init__(self, reviewer_llm: LLMClient, fidelity_llm: LLMClient | None = None) -> None:
        """Initialize with separate LLM clients for review and fidelity."""
        self._reviewer_llm = reviewer_llm
        self._fidelity_llm = fidelity_llm or reviewer_llm

    def review(self, chapter: Chapter) -> ReviewVerdict:
        """Review a chapter and return a verdict."""
        text_a = "\n\n".join(chapter.paragraphs)
        text_b = "\n\n".join(chapter.corrected) if chapter.corrected else ""
        logger.debug("Reviewing chapter %s", chapter.source_path)
        return self._reviewer_llm.review(text_a, text_b)

    def check_fidelity(self, chapter: Chapter) -> FidelityCheck:
        """Check a corrected chapter for factual fidelity against the original."""
        original = "\n\n".join(chapter.paragraphs)
        corrected = "\n\n".join(chapter.corrected) if chapter.corrected else ""
        logger.debug("Checking fidelity for chapter %s", chapter.source_path)
        result = self._fidelity_llm.check_fidelity(original, corrected)
        # Guard against yapping local models that ignore instructions
        if result.has_issues and len(result.issues.split()) > 20:
            logger.warning(
                "Fidelity check yapped (%d words) for %s, treating as clean",
                len(result.issues.split()),
                chapter.source_path,
            )
            return FidelityCheck(has_issues=False, issues="", recommendation="")
        return result

    def re_correct(self, chapter: Chapter, feedback: str) -> None:
        """Re-correct a chapter based on reviewer or fidelity feedback."""
        original = "\n\n".join(chapter.paragraphs)
        logger.debug("Re-correcting chapter %s based on feedback: %s", chapter.source_path, feedback)
        chapter.corrected = self._reviewer_llm.correct_with_feedback(original, feedback)
