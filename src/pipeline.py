"""Orchestrates the book correction pipeline with optional review."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from domain import Book
from repository import EpubRepository
from services import CorrectionService, ReviewService
from utils import estimate_tokens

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
    ) -> None:
        """Initialize the pipeline with required services."""
        self._correction = correction_service
        self._review = review_service
        self._repo = repository
        self._max_workers = max_workers
        self._opinion = opinion
        self._fidelity = fidelity
        self._output_dir = output_dir

    def run(self, book: Book, initial: int = 0, final: int = 0) -> None:
        """Run correction (and optional review) on the specified chapter range."""
        if initial < 0 or initial > len(book.chapters):
            raise ValueError("Initial chapter out of range")
        if final < 0 or final > len(book.chapters):
            raise ValueError("Final chapter out of range")
        if final < initial and final != 0:
            raise ValueError("Final must be >= initial")

        if final == 0:
            final = len(book.chapters)

        chapters_to_process = list(range(initial, final))
        total_chapters = len(chapters_to_process)
        chapter_tokens = {
            i: estimate_tokens("\n\n".join(book.chapters[i].paragraphs))
            for i in chapters_to_process
        }

        logger.debug(
            "Starting pipeline for %d chapter(s) with max_workers=%d opinion=%s",
            total_chapters,
            self._max_workers,
            self._opinion,
        )

        def correct_chapter(i: int) -> int:
            logger.debug("Submitting correction for chapter %d", i)
            self._correction.correct(book.chapters[i])
            return i

        start_time = time.perf_counter()
        completed = 0
        completed_tokens = 0

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {executor.submit(correct_chapter, i): i for i in chapters_to_process}
            for future in as_completed(futures):
                i = future.result()
                logger.debug("Correction completed for chapter %d", i)

                if self._opinion:
                    for attempt in range(3):
                        verdict = self._review.review(book.chapters[i])
                        logger.info("--- Review for Chapter %d (attempt %d) ---", i, attempt + 1)
                        logger.info("%s: %s", verdict.better, verdict.reasoning)

                        if verdict.better == "TEXT_B":
                            if self._fidelity:
                                fidelity = self._review.check_fidelity(book.chapters[i])
                                logger.info("Fidelity check: issues=%s %s", fidelity.has_issues, fidelity.issues)
                                if not fidelity.has_issues:
                                    logger.debug("Verdict for chapter %d is TEXT_B, fidelity clean", i)
                                    break
                                if attempt < 2:
                                    logger.info("  -> Fidelity issues in Chapter %d, re-correcting...", i)
                                    self._review.re_correct(book.chapters[i], fidelity.recommendation)
                                    continue
                                logger.debug("Verdict for chapter %d is TEXT_B, keeping corrected despite fidelity issues", i)
                                break
                            logger.debug("Verdict for chapter %d is TEXT_B", i)
                            break

                        if verdict.better == "TEXT_A" and attempt < 2:
                            logger.info("  -> Re-correcting Chapter %d based on review...", i)
                            self._review.re_correct(book.chapters[i], verdict.recommendation)
                        else:
                            logger.debug("Verdict for chapter %d is TEXT_A, keeping corrected version", i)
                            break

                self._repo.replace_chapter_html(book, i, self._output_dir)
                logger.debug("Replaced chapter HTML for chapter %d", i)

                completed += 1
                completed_tokens += chapter_tokens[i]

                elapsed = time.perf_counter() - start_time
                ch_per_sec = completed / elapsed if elapsed > 0 else 0.0
                tok_per_sec = completed_tokens / elapsed if elapsed > 0 else 0.0
                avg_time = elapsed / completed if completed > 0 else 0.0
                remaining = total_chapters - completed
                eta = remaining / ch_per_sec if ch_per_sec > 0 else 0.0

                logger.info(
                    "[%d/%d] Chapter %d | %.2f ch/s | %s tok/s | avg %.1fs/ch | ETA %.0fs",
                    completed,
                    total_chapters,
                    i,
                    ch_per_sec,
                    f"{tok_per_sec:,.0f}",
                    avg_time,
                    eta,
                )

        logger.debug("Pipeline finished for %d chapter(s)", total_chapters)
