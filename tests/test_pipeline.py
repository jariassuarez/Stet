import threading
from pathlib import Path

import pytest

from stet.domain import Book, Chapter
from stet.pipeline import BookCorrectionPipeline


class TestBookCorrectionPipeline:
    @pytest.fixture
    def mock_correction(self, mocker):
        service = mocker.MagicMock(spec=["correct", "correct_with_feedback"])

        def correct(chapter, *args):
            chapter.corrected = chapter.paragraphs.copy()

        service.correct.side_effect = correct
        service.correct_with_feedback.side_effect = correct
        return service

    @pytest.fixture
    def mock_review(self, mocker):
        return mocker.MagicMock(spec=["review", "check_fidelity"])

    @pytest.fixture
    def mock_repo(self, mocker):
        return mocker.MagicMock(spec=["save_copy", "output_path", "replace_chapters"])

    @pytest.fixture
    def pipeline(self, mock_correction, mock_review, mock_repo):
        return BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=True,
            fidelity=True,
            output_dir="/output",
        )

    @pytest.fixture
    def book(self):
        book = Book()
        book.source_epub = "test.epub"
        book.chapters = [
            Chapter(["ch1p1", "ch1p2"], "ch1.xhtml"),
            Chapter(["ch2p1", "ch2p2"], "ch2.xhtml"),
        ]
        return book

    def test_run_basic(self, pipeline, mock_correction, mock_review, mock_repo, book):
        from stet.models import FidelityCheck, ReviewVerdict

        mock_review.review.return_value = ReviewVerdict(
            better="TEXT_B",
            reasoning="Good.",
            text_a_quality="Poor",
            text_b_quality="Good",
            comparison="Better.",
            recommendation="Improve flow.",
        )
        mock_review.check_fidelity.return_value = FidelityCheck(has_issues=False, issues="", recommendation="")

        pipeline.run(book)

        assert mock_correction.correct.call_count == 2
        assert mock_review.review.call_count == 2
        assert mock_review.check_fidelity.call_count == 2
        mock_repo.replace_chapters.assert_called_once_with(book, range(2), "/output", fresh_copy=False)

    def test_run_no_opinion(self, mock_correction, mock_review, mock_repo, book):
        from stet.models import FidelityCheck

        mock_review.check_fidelity.return_value = FidelityCheck(has_issues=False, issues="", recommendation="")
        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=False,
            fidelity=True,
            output_dir="/output",
        )

        pipeline.run(book)

        assert mock_correction.correct.call_count == 2
        mock_review.review.assert_not_called()
        assert mock_review.check_fidelity.call_count == 2
        mock_repo.replace_chapters.assert_called_once_with(book, range(2), "/output", fresh_copy=False)

    def test_run_with_range(self, pipeline, mock_correction, mock_review, mock_repo, book):
        from stet.models import FidelityCheck, ReviewVerdict

        mock_review.review.return_value = ReviewVerdict(
            better="TEXT_B",
            reasoning="Good.",
            text_a_quality="Poor",
            text_b_quality="Good",
            comparison="Better.",
            recommendation="Improve flow.",
        )
        mock_review.check_fidelity.return_value = FidelityCheck(has_issues=False, issues="", recommendation="")

        pipeline.run(book, initial=0, final=1)

        assert mock_correction.correct.call_count == 1
        mock_repo.replace_chapters.assert_called_once()

    def test_run_review_selects_paragraphs_and_fidelity_gives_final_verdict(
        self, pipeline, mock_correction, mock_review, mock_repo, book
    ):
        from stet.models import FidelityCheck, ReviewVerdict

        # Paragraph-by-paragraph review selects best paragraphs without rejecting the chapter;
        # fidelity gives the final verdict.
        mock_review.review.return_value = ReviewVerdict(
            better="TEXT_A",
            reasoning="Kept original on weak paragraphs.",
            text_a_quality="Good",
            text_b_quality="Mixed",
            comparison="Selected per paragraph.",
            recommendation="",
        )
        mock_review.check_fidelity.return_value = FidelityCheck(has_issues=False, issues="", recommendation="")

        pipeline.run(book, initial=0, final=1)

        assert mock_correction.correct.call_count == 1
        assert mock_correction.correct_with_feedback.call_count == 0
        mock_review.review.assert_called_once()
        mock_review.check_fidelity.assert_called_once()

    def test_run_keeps_original_after_three_attempts(self, pipeline, mock_correction, mock_review, mock_repo, book):
        from stet.models import FidelityCheck, ReviewVerdict

        mock_review.review.return_value = ReviewVerdict(
            better="TEXT_B",
            reasoning="Fluent.",
            text_a_quality="Stiff",
            text_b_quality="Fluent",
            comparison="B wins.",
            recommendation="",
        )
        mock_review.check_fidelity.return_value = FidelityCheck(
            has_issues=True, issues="Omitted sentence.", recommendation="Restore sentence."
        )

        pipeline.run(book, initial=0, final=1)

        # correct called once by thread pool; 2 re-corrections via re_correct
        assert mock_correction.correct.call_count == 1
        assert mock_correction.correct_with_feedback.call_count == 2
        assert book.chapters[0].corrected == []
        assert mock_review.review.call_count == 3
        assert mock_review.check_fidelity.call_count == 3
        mock_repo.replace_chapters.assert_called_once()

    def test_run_fidelity_issues_trigger_re_correction(self, pipeline, mock_correction, mock_review, mock_repo, book):
        from stet.models import FidelityCheck, ReviewVerdict

        # Blind review likes corrected, but fidelity fails then passes
        mock_review.review.side_effect = [
            ReviewVerdict(
                better="TEXT_B",
                reasoning="Good.",
                text_a_quality="Poor",
                text_b_quality="Good",
                comparison="Better.",
                recommendation="Improve flow.",
            ),
            ReviewVerdict(
                better="TEXT_B",
                reasoning="Good.",
                text_a_quality="Poor",
                text_b_quality="Good",
                comparison="Better.",
                recommendation="Improve flow.",
            ),
        ]
        mock_review.check_fidelity.side_effect = [
            FidelityCheck(has_issues=True, issues="Names changed.", recommendation="Restore names."),
            FidelityCheck(has_issues=False, issues="", recommendation=""),
        ]

        pipeline.run(book, initial=0, final=1)

        assert mock_correction.correct.call_count == 1
        assert mock_review.review.call_count == 2
        assert mock_review.check_fidelity.call_count == 2
        mock_correction.correct_with_feedback.assert_called_once_with(book.chapters[0], "Restore names.")
        mock_repo.replace_chapters.assert_called_once()

    def test_run_fidelity_issues_exhausted(self, pipeline, mock_correction, mock_review, mock_repo, book):
        from stet.models import FidelityCheck, ReviewVerdict

        # Blind review always likes corrected, but fidelity always fails
        mock_review.review.return_value = ReviewVerdict(
            better="TEXT_B",
            reasoning="Good.",
            text_a_quality="Poor",
            text_b_quality="Good",
            comparison="Better.",
            recommendation="Improve flow.",
        )
        mock_review.check_fidelity.return_value = FidelityCheck(
            has_issues=True, issues="Omissions.", recommendation="Restore omitted content."
        )

        pipeline.run(book, initial=0, final=1)

        assert mock_correction.correct.call_count == 1
        assert mock_review.review.call_count == 3
        assert mock_review.check_fidelity.call_count == 3
        assert mock_correction.correct_with_feedback.call_count == 2
        assert book.chapters[0].corrected == []
        mock_repo.replace_chapters.assert_called_once()

    def test_run_invalid_initial_negative(self, pipeline, book):
        with pytest.raises(ValueError, match="Initial chapter out of range"):
            pipeline.run(book, initial=-1)

    def test_run_invalid_initial_too_large(self, pipeline, book):
        with pytest.raises(ValueError, match="Initial chapter out of range"):
            pipeline.run(book, initial=10)

    def test_run_invalid_final_negative(self, pipeline, book):
        with pytest.raises(ValueError, match="Final chapter out of range"):
            pipeline.run(book, final=-1)

    def test_run_invalid_final_too_large(self, pipeline, book):
        with pytest.raises(ValueError, match="Final chapter out of range"):
            pipeline.run(book, final=10)

    def test_run_final_less_than_initial(self, pipeline, book):
        with pytest.raises(ValueError, match="Final must be >= initial"):
            pipeline.run(book, initial=2, final=1)

    def test_run_no_fidelity(self, mock_correction, mock_review, mock_repo, book):
        from stet.models import ReviewVerdict

        mock_review.review.return_value = ReviewVerdict(
            better="TEXT_B",
            reasoning="Good.",
            text_a_quality="Poor",
            text_b_quality="Good",
            comparison="Better.",
            recommendation="Improve flow.",
        )

        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=True,
            fidelity=False,
            output_dir="/output",
        )

        pipeline.run(book, initial=0, final=1)

        assert mock_correction.correct.call_count == 1
        assert mock_review.review.call_count == 1
        mock_review.check_fidelity.assert_not_called()
        mock_repo.replace_chapters.assert_called_once()

    def test_run_empty_book(self, pipeline):
        empty_book = Book()
        empty_book.source_epub = "empty.epub"
        pipeline.run(empty_book)
        mock_correction = pipeline._correction
        mock_correction.correct.assert_not_called()

    def test_run_emits_pipeline_events(self, mock_correction, mock_review, mock_repo, book):
        from stet.models import FidelityCheck, ReviewVerdict
        from stet.pipeline import PipelineEvent

        mock_review.review.return_value = ReviewVerdict(
            better="TEXT_B",
            reasoning="Good.",
            text_a_quality="Poor",
            text_b_quality="Good",
            comparison="Better.",
            recommendation="Improve flow.",
        )
        mock_review.check_fidelity.return_value = FidelityCheck(has_issues=False, issues="", recommendation="")
        events: list[PipelineEvent] = []
        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=True,
            fidelity=True,
            output_dir="/output",
            on_event=events.append,
        )

        pipeline.run(book, initial=0, final=1)

        stages = [e.stage for e in events]
        assert "editing" in stages
        assert "reviewing" in stages
        assert "fidelity" in stages
        assert "accepted" in stages
        assert stages[-2:] == ["saving", "saved"]
        accepted = [e for e in events if e.stage == "accepted"]
        assert accepted[0].chapter_index == 0
        assert accepted[0].completed == 1
        assert accepted[0].total == 1

    def test_run_cooperative_cancellation_skips_save(self, mock_correction, mock_review, mock_repo, book):
        import threading

        from stet.pipeline import PipelineCancelledError, PipelineEvent

        cancel = threading.Event()
        events: list[PipelineEvent] = []

        def cancel_during_correct(chapter, *args):
            chapter.corrected = chapter.paragraphs.copy()
            cancel.set()

        mock_correction.correct.side_effect = cancel_during_correct
        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=False,
            fidelity=False,
            output_dir="/output",
            on_event=events.append,
            cancel_event=cancel,
        )

        with pytest.raises(PipelineCancelledError):
            pipeline.run(book)

        mock_repo.replace_chapters.assert_not_called()
        assert any(e.stage == "cancelled" for e in events)

    def test_guard_failure_passes_flagged_paragraphs_to_retry(self, mock_correction, mock_review, mock_repo):
        chapter = Chapter(
            [
                "The first paragraph has no special numbers at all.",
                "The expedition left with 42 horses and 7 wagons in 1892.",
            ],
            "ch0.xhtml",
        )
        book = Book()
        book.chapters = [chapter]

        def first_edit(ch):
            ch.corrected = [
                "The first paragraph has no special numbers at all.",
                "The expedition left with many horses and several wagons.",
            ]

        def second_edit(ch, feedback, *, flagged_paragraphs=None):
            ch.corrected = list(ch.paragraphs)

        mock_correction.correct.side_effect = first_edit
        mock_correction.correct_with_feedback.side_effect = second_edit

        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=False,
            fidelity=False,
            output_dir="/output",
            enable_guards=True,
        )
        pipeline.run(book)

        mock_correction.correct_with_feedback.assert_called_once()
        _, kwargs = mock_correction.correct_with_feedback.call_args
        assert kwargs["flagged_paragraphs"] == [1]
        assert pipeline.last_report is not None
        assert pipeline.last_report.accepted_count == 1
        assert pipeline.last_report.chapters[0].attempts == 2
        assert len(pipeline.last_report.chapters[0].feedback_history) == 1

    def test_manual_chapter_review_hook_applies_user_selection_and_receives_verdicts(
        self, mock_correction, mock_review, mock_repo
    ):
        from stet.models import FidelityCheck, ReviewVerdict
        from stet.pipeline import ChapterReviewContext

        chapter = Chapter(["Original one.", "Original two."], "ch0.xhtml")
        book = Book()
        book.chapters = [chapter]

        def edit(ch):
            ch.corrected = ["Edited one.", "Edited two."]

        verdict = ReviewVerdict(
            better="TEXT_B",
            reasoning="Smoother.",
            text_a_quality="Stiff",
            text_b_quality="Fluent",
            comparison="B reads better.",
            recommendation="",
        )
        fidelity = FidelityCheck(has_issues=False, issues="", recommendation="")
        mock_correction.correct.side_effect = edit
        mock_review.review.return_value = verdict
        mock_review.check_fidelity.return_value = fidelity

        seen: list[ChapterReviewContext] = []

        def approve_partial(ctx: ChapterReviewContext) -> list[str]:
            seen.append(ctx)
            return [ctx.edited[0], ctx.originals[1]]

        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=True,
            fidelity=True,
            output_dir="/output",
            on_chapter_review=approve_partial,
        )
        pipeline.run(book)

        assert len(seen) == 1
        assert seen[0].review_verdict == verdict
        assert seen[0].fidelity_check == fidelity
        assert chapter.corrected == ["Edited one.", "Original two."]
        mock_repo.replace_chapters.assert_called_once()

    def test_manual_chapter_review_hook_cancel_aborts_before_save(self, mock_correction, mock_review, mock_repo):
        from stet.pipeline import PipelineCancelledError

        chapter = Chapter(["Original one."], "ch0.xhtml")
        book = Book()
        book.chapters = [chapter]
        mock_correction.correct.side_effect = lambda ch: setattr(ch, "corrected", ["Edited one."])

        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=False,
            fidelity=False,
            output_dir="/output",
            on_chapter_review=lambda _ctx: None,
        )
        with pytest.raises(PipelineCancelledError):
            pipeline.run(book)

        mock_repo.replace_chapters.assert_not_called()

    def test_manual_review_populates_missing_verdicts_after_three_guard_rejections(
        self, mock_correction, mock_review, mock_repo
    ):
        from stet.models import FidelityCheck, ReviewVerdict

        chapter = Chapter(["The expedition departed on May 14, 1892 with 42 horses."], "ch0.xhtml")
        book = Book()
        book.chapters = [chapter]

        def edit(ch, *_args, **_kwargs):
            # Drops numbers on every attempt, failing deterministic guards before review/fidelity.
            ch.corrected = ["The expedition departed in May with many horses."]

        verdict = ReviewVerdict(
            better="TEXT_A",
            reasoning="Original is better.",
            text_a_quality="Good",
            text_b_quality="Awkward",
            comparison="A wins.",
            recommendation="Keep it natural.",
        )
        fidelity = FidelityCheck(has_issues=True, issues="Dropped numbers.", recommendation="Restore numbers.")
        mock_correction.correct.side_effect = edit
        mock_correction.correct_with_feedback.side_effect = edit
        mock_review.review.return_value = verdict
        mock_review.check_fidelity.return_value = fidelity

        waited_batches: list[list[int]] = []
        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=True,
            fidelity=True,
            enable_guards=True,
            output_dir="/output",
            defer_save=True,
            on_batch_wait=lambda batch: waited_batches.append(batch) or True,
        )
        pipeline.run(book)

        assert waited_batches == [[0]]
        ctx = pipeline.chapter_reviews[0]
        assert ctx.auto_outcome == "kept_original"
        assert ctx.review_verdict == verdict
        assert ctx.fidelity_check == fidelity
        mock_review.review.assert_called_once()
        mock_review.check_fidelity.assert_called_once()
        mock_repo.replace_chapters.assert_not_called()

    def test_stale_verdict_not_leaked_when_later_attempt_fails_guard(self, mock_correction, mock_review, mock_repo):
        from stet.models import FidelityCheck, ReviewVerdict

        chapter = Chapter(["The expedition departed on May 14, 1892 with 42 horses."], "ch0.xhtml")
        book = Book()
        book.chapters = [chapter]

        attempts = [
            ["The expedition left on May 14, 1892 with 42 horses."],  # attempt 1: passes guard, fails fidelity
            ["The expedition left in May with many horses."],  # attempt 2: fails guard
            ["The expedition departed in May with many horses."],  # attempt 3: fails guard
        ]
        call_idx = 0

        def edit(ch, *_args, **_kwargs):
            nonlocal call_idx
            ch.corrected = attempts[call_idx]
            call_idx += 1

        mock_correction.correct.side_effect = edit
        mock_correction.correct_with_feedback.side_effect = edit
        mock_review.review.return_value = ReviewVerdict(
            better="TEXT_B",
            reasoning="Good.",
            text_a_quality="OK",
            text_b_quality="Good",
            comparison="B.",
            recommendation="",
        )
        mock_review.check_fidelity.return_value = FidelityCheck(
            has_issues=True, issues="Attempt 1 issue.", recommendation="Fix."
        )

        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=True,
            fidelity=True,
            enable_guards=True,
            output_dir="/output",
        )
        pipeline.run(book)

        ctx = pipeline.chapter_reviews[0]
        assert ctx.auto_outcome == "kept_original"
        # Attempt 3 failed on guard, so stale attempt 1 review/fidelity verdicts must NOT be attached.
        assert ctx.guard_note is not None
        assert ctx.review_verdict is None
        assert ctx.fidelity_check is None

    def test_cancellation_does_not_wait_for_blocked_worker(self, mock_correction, mock_review, mock_repo):
        from stet.pipeline import PipelineCancelledError

        book = Book()
        book.chapters = [Chapter(["Original one."], "ch0.xhtml")]
        started = threading.Event()
        release = threading.Event()
        cancel = threading.Event()
        errors: list[BaseException] = []

        def block(chapter, *_args, **_kwargs):
            started.set()
            release.wait(timeout=30)
            chapter.corrected = chapter.paragraphs.copy()

        mock_correction.correct.side_effect = block
        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=False,
            fidelity=False,
            output_dir="/output",
            cancel_event=cancel,
        )

        def run_pipeline():
            try:
                pipeline.run(book)
            except BaseException as exc:  # pragma: no cover - inspected below
                errors.append(exc)

        thread = threading.Thread(target=run_pipeline)
        thread.start()
        try:
            assert started.wait(timeout=5), "worker did not start"
            cancel.set()
            thread.join(timeout=3)
            assert not thread.is_alive(), "pipeline waited for the blocked worker to finish"
        finally:
            release.set()
            thread.join(timeout=5)

        assert len(errors) == 1
        assert isinstance(errors[0], PipelineCancelledError)
        mock_repo.replace_chapters.assert_not_called()

    def test_review_is_not_called_when_cancelled(self, mock_correction, mock_review, mock_repo):
        from stet.pipeline import PipelineCancelledError, PipelineEvent

        cancel = threading.Event()
        cancel.set()
        events: list[PipelineEvent] = []
        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=True,
            fidelity=False,
            output_dir="/output",
            on_event=events.append,
            cancel_event=cancel,
        )

        with pytest.raises(PipelineCancelledError):
            pipeline._run_review(Chapter(["Original one."], "ch0.xhtml"), 0, 1, 1)

        mock_review.review.assert_not_called()
        assert events == []

    def test_manual_review_backfill_is_not_started_when_cancelled(self, mock_correction, mock_review, mock_repo):
        from stet.pipeline import PipelineCancelledError

        cancel = threading.Event()
        cancel.set()
        chapter = Chapter(["Original one."], "ch0.xhtml")
        chapter.corrected = ["Edited one."]
        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=True,
            fidelity=False,
            output_dir="/output",
            on_batch_wait=lambda batch: True,
            cancel_event=cancel,
        )

        with pytest.raises(PipelineCancelledError):
            pipeline._populate_missing_verdicts_for_manual_review(chapter, 0, 1, None, None)

        mock_review.review.assert_not_called()

    def test_partial_range_preserves_checkpointed_chapters_outside_range(
        self, tmp_path, mock_correction, mock_review, mock_repo, minimal_epub_path
    ):
        from stet.checkpoint import CheckpointStore, checkpoint_path, file_sha256

        book = Book()
        book.source_epub = minimal_epub_path
        book.chapters = [
            Chapter(["ch0 p1"], "OEBPS/chapter1.xhtml"),
            Chapter(["ch1 p1"], "OEBPS/chapter2.xhtml"),
            Chapter(["ch2 p1"], "OEBPS/chapter3.xhtml"),
        ]
        dest = tmp_path / "out" / "minimal.epub"
        mock_repo.output_path.return_value = dest
        source_hash = file_sha256(Path(minimal_epub_path))
        cp_file = checkpoint_path(dest)
        seed = CheckpointStore.load(cp_file, source_hash)
        seed.record(0, ["Checkpointed ch0"])

        mock_correction.correct.side_effect = lambda chapter: setattr(
            chapter, "corrected", [f"Edited {p}" for p in chapter.paragraphs]
        )

        def build_pipeline() -> BookCorrectionPipeline:
            return BookCorrectionPipeline(
                correction_service=mock_correction,
                review_service=mock_review,
                repository=mock_repo,
                max_workers=1,
                opinion=False,
                fidelity=False,
                output_dir=str(tmp_path / "out"),
                resume=True,
            )

        build_pipeline().run(book, initial=1, final=2)

        assert cp_file.is_file()
        assert CheckpointStore.load(cp_file, source_hash).chapters == {0: ["Checkpointed ch0"]}

        build_pipeline().run(book)

        assert not cp_file.exists()

    def test_manual_review_context_candidate_reflects_backfilled_review_selection(
        self, mock_correction, mock_review, mock_repo
    ):
        from stet.models import ReviewVerdict

        chapter = Chapter(["The expedition departed on May 14, 1892 with 42 horses."], "ch0.xhtml")
        book = Book()
        book.chapters = [chapter]

        def edit(ch, *_args, **_kwargs):
            ch.corrected = ["The expedition departed in May with many horses."]

        verdict = ReviewVerdict(
            better="TEXT_A",
            reasoning="Original is better.",
            text_a_quality="Good",
            text_b_quality="Awkward",
            comparison="A wins.",
            recommendation="",
        )

        def review_selects_originals(ch):
            ch.corrected = list(ch.paragraphs)
            return verdict

        mock_correction.correct.side_effect = edit
        mock_correction.correct_with_feedback.side_effect = edit
        mock_review.review.side_effect = review_selects_originals

        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=True,
            fidelity=False,
            enable_guards=True,
            output_dir="/output",
            defer_save=True,
            on_batch_wait=lambda batch: True,
        )
        pipeline.run(book)

        ctx = pipeline.chapter_reviews[0]
        assert ctx.auto_outcome == "kept_original"
        assert ctx.review_verdict == verdict
        assert ctx.edited == tuple(chapter.paragraphs)
        mock_review.review.assert_called_once()


@pytest.mark.parametrize("cancel_after_first", [False, True])
def test_incremental_epub_handles_out_of_order_results_and_cancellation(
    tmp_path, minimal_epub_path, cancel_after_first
):
    from stet.epub import EpubParser
    from stet.pipeline import PipelineCancelledError
    from stet.repository import EpubRepository
    from stet.services import CorrectionService, ReviewService

    book = EpubParser().parse(minimal_epub_path)
    dest = tmp_path / "out" / Path(minimal_epub_path).name
    released = threading.Event()
    cancel = threading.Event()
    completed = []

    class Editor:
        def correct(self, text):
            if "Beginning" in text:
                assert released.wait(5)
            return ["Edited " + p for p in text.split("\n\n")]

    def observe(event):
        if event.stage != "accepted":
            return
        completed.append(event.chapter_index)
        output = EpubParser().parse(str(dest))
        assert output.chapters[1].paragraphs[0].startswith("Edited ")
        if len(completed) == 1:
            assert output.chapters[0].paragraphs == book.chapters[0].paragraphs
            if cancel_after_first:
                cancel.set()
            released.set()

    pipeline = BookCorrectionPipeline(
        CorrectionService(Editor()),
        ReviewService(Editor()),
        EpubRepository(),
        max_workers=2,
        opinion=False,
        fidelity=False,
        output_dir=str(dest.parent),
        fresh_copy=True,
        publish_incrementally=True,
        on_event=observe,
        cancel_event=cancel,
        resume=False,
    )
    try:
        if cancel_after_first:
            with pytest.raises(PipelineCancelledError):
                pipeline.run(book)
            assert completed == [1]
        else:
            pipeline.run(book)
            assert completed == [1, 0]
    finally:
        released.set()
    output = EpubParser().parse(str(dest))
    assert output.chapters[1].paragraphs[0].startswith("Edited ")
    assert output.chapters[0].paragraphs[0].startswith("Edited ") is not cancel_after_first
    assert not list(dest.parent.glob(".stet-*"))


def test_accepted_names_enforced_before_next_chapter_and_rejected_names_discarded(tmp_path, monkeypatch, mocker):
    from stet.glossary import LearnedGlossary
    from stet.models import DiscoveredName, NamedChapter
    from stet.services import CorrectionService, ReviewService

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    book = Book()
    book.chapters = [Chapter(["Mira entered London."]), Chapter(["Mira visited London."]), Chapter(["Bob left."])]
    learned = LearnedGlossary(tmp_path / "book.epub", "translation", "French")
    prior = []

    class Editor:
        def edit_paragraphs(self, paragraphs, previous, feedback):
            prior.append((dict(learned.entries), bool(feedback)))
            if "Bob" in paragraphs[0]:
                return NamedChapter(
                    paragraphs=["Bob left."], names=[DiscoveredName(kind="character", source="Bob", target="Bob")]
                )
            place = "Londres" if "entered" in paragraphs[0] or feedback else "London"
            return NamedChapter(
                paragraphs=[f"Mira arrive à {place}."],
                names=[
                    DiscoveredName(kind="place", source="London", target=place),
                    DiscoveredName(kind="character", source="Mira", target="Mira"),
                ],
            )

    pipeline = BookCorrectionPipeline(
        CorrectionService(Editor()),
        ReviewService(Editor()),
        mocker.Mock(),
        max_workers=1,
        mode="translation",
        target_language="French",
        enable_guards=True,
        opinion=False,
        fidelity=False,
        learned=learned,
    )
    pipeline.run(book)
    assert prior[:3] == [
        ({}, False),
        ({"Mira": "Mira", "London": "Londres"}, False),
        ({"Mira": "Mira", "London": "Londres"}, True),
    ]
    assert learned.entries == {"Mira": "Mira", "London": "Londres"}
    assert book.chapters[1].corrected == ["Mira arrive à Londres."]
    assert book.chapters[2].corrected == []


def test_parallel_acceptance_retries_a_conflicting_translation(tmp_path, monkeypatch, mocker):
    from stet.glossary import LearnedGlossary
    from stet.models import DiscoveredName, FidelityCheck, NamedChapter
    from stet.services import CorrectionService, ReviewService

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    book = Book()
    book.chapters = [Chapter(["Mira entered London."]), Chapter(["Mira visited London."])]
    learned = LearnedGlossary(tmp_path / "book.epub", "translation", "French")
    barrier = threading.Barrier(2)

    class Model:
        def edit_paragraphs(self, paragraphs, previous, feedback):
            place = learned.entries["London"] if feedback else ("Londres" if "entered" in paragraphs[0] else "London")
            return NamedChapter(
                paragraphs=[f"Mira arrive à {place}."],
                names=[DiscoveredName(kind="place", source="London", target=place)],
            )

        def check_fidelity(self, original, corrected):
            if not learned.entries:
                barrier.wait(timeout=5)
            return FidelityCheck(has_issues=False, issues="", recommendation="")

    pipeline = BookCorrectionPipeline(
        CorrectionService(Model()),
        ReviewService(Model()),
        mocker.Mock(),
        max_workers=2,
        mode="translation",
        target_language="French",
        enable_guards=True,
        opinion=False,
        fidelity=True,
        learned=learned,
    )
    pipeline.run(book)
    assert sorted(ch.attempts for ch in pipeline.last_report.chapters) == [1, 2]
    assert all(ch.corrected == [f"Mira arrive à {learned.entries['London']}."] for ch in book.chapters)


def test_translation_skips_style_review_including_manual_diagnostics(mocker):
    from stet.models import FidelityCheck
    from stet.services import CorrectionService, ReviewService

    book = Book()
    book.chapters = [Chapter(["The train arrived late."]), Chapter(["The train arrived late."])]
    model = mocker.Mock(spec=["correct", "correct_with_feedback", "review", "check_fidelity"])
    model.correct.side_effect = [["Le train est arrivé en retard."], ["The train arrived late."]]
    model.correct_with_feedback.return_value = ["The train arrived late."]
    model.check_fidelity.return_value = FidelityCheck(has_issues=False, issues="", recommendation="")
    model.review.side_effect = AssertionError("style reviewer called during translation")
    pipeline = BookCorrectionPipeline(
        CorrectionService(model),
        ReviewService(model),
        mocker.Mock(),
        max_workers=1,
        mode="translation",
        target_language="French",
        enable_guards=True,
        opinion=True,
        fidelity=True,
        defer_save=True,
        on_batch_wait=lambda _: True,
    )
    pipeline.run(book)
    assert pipeline.chapter_reviews[0].auto_outcome == "accepted"
    assert pipeline.chapter_reviews[1].auto_outcome == "translation_failed"
    model.review.assert_not_called()
    assert model.check_fidelity.called
