"""Run chapter edits and checks in parallel, then commit the EPUB update."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from stet.domain import Book, Chapter
from stet.repository import EpubRepository
from stet.services import CorrectionService, ReviewService
from stet.utils import estimate_tokens

logger = logging.getLogger(__name__)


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

    def _feedback(self, chapter: Chapter) -> str | None:
        if not any(paragraph.strip() for paragraph in chapter.corrected):
            return "Return the chapter text with its original paragraphs."
        if len(chapter.corrected) != len(chapter.paragraphs):
            return "Return one result per input paragraph, using an empty string for a removed watermark."
        if self._opinion:
            verdict = self._review.review(chapter)
            if verdict.better == "TEXT_A":
                return (
                    verdict.recommendation
                    or verdict.reasoning
                    or "Improve fluency while preserving the original meaning."
                )
        if self._fidelity:
            fidelity = self._review.check_fidelity(chapter)
            if fidelity.has_issues:
                return fidelity.recommendation or fidelity.issues
        return None

    def _correct_chapter(self, chapter: Chapter, index: int) -> None:
        chapter.corrected = []
        if not chapter.paragraphs:
            return
        self._correction.correct(chapter)
        for attempt in range(3):
            feedback = self._feedback(chapter)
            if feedback is None:
                return
            if attempt < 2:
                logger.info("Re-editing chapter %d after check %d", index, attempt + 1)
                self._correction.correct_with_feedback(chapter, feedback)
        logger.warning("Keeping original text for chapter %d after three unsuccessful attempts", index)
        chapter.corrected = []

    def run(self, book: Book, initial: int = 0, final: int = 0) -> None:
        """Run correction on the specified range and save all selected chapters together."""
        indices = self.chapter_range(book, initial, final)
        if not indices:
            if self._fresh_copy:
                self._repo.save_copy(book, self._output_dir)
            return

        start = time.perf_counter()
        completed_tokens = 0
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {executor.submit(self._correct_chapter, book.chapters[i], i): i for i in indices}
            try:
                for completed, future in enumerate(as_completed(futures), start=1):
                    future.result()
                    index = futures[future]
                    completed_tokens += estimate_tokens("\n\n".join(book.chapters[index].paragraphs))
                    elapsed = time.perf_counter() - start
                    logger.info(
                        "[%d/%d] Chapter %d | %.1fs elapsed | %.0f estimated input tok/s",
                        completed,
                        len(indices),
                        index,
                        elapsed,
                        completed_tokens / elapsed if elapsed else 0,
                    )
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise

        self._repo.replace_chapters(book, indices, self._output_dir, fresh_copy=self._fresh_copy)
