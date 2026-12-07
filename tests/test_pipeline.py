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
        return mocker.MagicMock(spec=["save_copy", "replace_chapters"])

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

    def test_run_re_correct_on_original(self, pipeline, mock_correction, mock_review, mock_repo, book):
        from stet.models import FidelityCheck, ReviewVerdict

        # First review says TEXT_A, second says TEXT_B
        mock_review.review.side_effect = [
            ReviewVerdict(
                better="TEXT_A",
                reasoning="Try again.",
                text_a_quality="Good",
                text_b_quality="Poor",
                comparison="Worse.",
                recommendation="Preserve tone.",
            ),
            ReviewVerdict(
                better="TEXT_B",
                reasoning="Better now.",
                text_a_quality="Poor",
                text_b_quality="Good",
                comparison="Better.",
                recommendation="Improve flow.",
            ),
        ]
        mock_review.check_fidelity.return_value = FidelityCheck(has_issues=False, issues="", recommendation="")

        pipeline.run(book, initial=0, final=1)

        # correct is called once by the thread pool; re_correct handles retries
        assert mock_correction.correct.call_count == 1
        mock_correction.correct_with_feedback.assert_called_once_with(book.chapters[0], "Preserve tone.")

    def test_run_keeps_original_after_three_attempts(self, pipeline, mock_correction, mock_review, mock_repo, book):
        from stet.models import ReviewVerdict

        # Always says TEXT_A
        mock_review.review.return_value = ReviewVerdict(
            better="TEXT_A",
            reasoning="Still bad.",
            text_a_quality="Good",
            text_b_quality="Poor",
            comparison="Worse.",
            recommendation="Preserve tone.",
        )

        pipeline.run(book, initial=0, final=1)

        # correct called once by thread pool; 2 re-corrections via re_correct
        assert mock_correction.correct.call_count == 1
        assert mock_correction.correct_with_feedback.call_count == 2
        assert book.chapters[0].corrected == []
        assert mock_review.review.call_count == 3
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

    def test_manual_review_populates_missing_fidelity_verdict_after_three_rejected_attempts(
        self, mock_correction, mock_review, mock_repo
    ):
        from stet.models import FidelityCheck, ReviewVerdict

        chapter = Chapter(["Original paragraph."], "ch0.xhtml")
        book = Book()
        book.chapters = [chapter]

        def edit(ch, *_args, **_kwargs):
            ch.corrected = ["Candidate edit."]

        rejected_verdict = ReviewVerdict(
            better="TEXT_A",
            reasoning="Original is better.",
            text_a_quality="Good",
            text_b_quality="Awkward",
            comparison="A wins.",
            recommendation="Keep it natural.",
        )
        fidelity = FidelityCheck(has_issues=False, issues="", recommendation="")
        mock_correction.correct.side_effect = edit
        mock_correction.correct_with_feedback.side_effect = edit
        mock_review.review.return_value = rejected_verdict
        mock_review.check_fidelity.return_value = fidelity

        waited_batches: list[list[int]] = []
        pipeline = BookCorrectionPipeline(
            correction_service=mock_correction,
            review_service=mock_review,
            repository=mock_repo,
            max_workers=1,
            opinion=True,
            fidelity=True,
            output_dir="/output",
            defer_save=True,
            on_batch_wait=lambda batch: waited_batches.append(batch) or True,
        )
        pipeline.run(book)

        assert waited_batches == [[0]]
        ctx = pipeline.chapter_reviews[0]
        assert ctx.auto_outcome == "kept_original"
        assert ctx.review_verdict == rejected_verdict
        assert ctx.fidelity_check == fidelity
        mock_review.check_fidelity.assert_called_once()
        mock_repo.replace_chapters.assert_not_called()
