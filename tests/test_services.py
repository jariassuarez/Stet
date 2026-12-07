from stet.domain import Chapter
from stet.models import FidelityCheck, ReviewVerdict
from stet.services import CorrectionService, ReviewService


class TestCorrectionService:
    def test_correct_updates_chapter(self, mocker):
        mock_llm = mocker.MagicMock()
        mock_llm.correct.return_value = ["fixed1", "fixed2"]

        service = CorrectionService(mock_llm)
        chapter = Chapter(["orig1", "orig2"], "ch.xhtml")

        service.correct(chapter)

        mock_llm.correct.assert_called_once_with("orig1\n\norig2")
        assert chapter.corrected == ["fixed1", "fixed2"]

    def test_correct_empty_chapter(self, mocker):
        mock_llm = mocker.MagicMock()
        mock_llm.correct.return_value = []

        service = CorrectionService(mock_llm)
        chapter = Chapter([])

        service.correct(chapter)

        mock_llm.correct.assert_called_once_with("")
        assert chapter.corrected == []

    def test_correct_with_feedback(self, mocker):
        mock_editor = mocker.MagicMock()
        mock_editor.correct_with_feedback.return_value = ["revised"]

        service = CorrectionService(mock_editor)
        chapter = Chapter(["orig1", "orig2"], "ch.xhtml")
        chapter.corrected = ["bad1", "bad2"]

        service.correct_with_feedback(chapter, "Keep names.")

        mock_editor.correct_with_feedback.assert_called_once_with("orig1\n\norig2", "Keep names.")
        assert chapter.corrected == ["revised"]


class TestReviewService:
    def test_review(self, mocker):
        mock_reviewer = mocker.MagicMock()
        expected = ReviewVerdict(
            better="TEXT_B",
            reasoning="Good.",
            text_a_quality="Poor",
            text_b_quality="Good",
            comparison="Better.",
            recommendation="Improve flow.",
        )
        mock_reviewer.review.return_value = expected

        service = ReviewService(mock_reviewer)
        chapter = Chapter(["orig1", "orig2"], "ch.xhtml")
        chapter.corrected = ["fixed1", "fixed2"]

        result = service.review(chapter)

        mock_reviewer.review.assert_called_once_with("orig1\n\norig2", "fixed1\n\nfixed2")
        assert result is expected

    def test_review_no_correction(self, mocker):
        mock_reviewer = mocker.MagicMock()
        expected = ReviewVerdict(
            better="TEXT_A",
            reasoning="Bad.",
            text_a_quality="Good",
            text_b_quality="Poor",
            comparison="Worse.",
            recommendation="Preserve tone.",
        )
        mock_reviewer.review.return_value = expected

        service = ReviewService(mock_reviewer)
        chapter = Chapter(["orig1"], "ch.xhtml")
        # corrected is empty

        result = service.review(chapter)

        mock_reviewer.review.assert_called_once_with("orig1", "")
        assert result is expected

    def test_check_fidelity(self, mocker):
        mock_fidelity = mocker.MagicMock()
        expected = FidelityCheck(has_issues=True, issues="Names changed.", recommendation="Restore names.")
        mock_fidelity.check_fidelity.return_value = expected

        service = ReviewService(mocker.MagicMock(), mock_fidelity)
        chapter = Chapter(["orig1", "orig2"], "ch.xhtml")
        chapter.corrected = ["fixed1", "fixed2"]

        result = service.check_fidelity(chapter)

        mock_fidelity.check_fidelity.assert_called_once_with("orig1\n\norig2", "fixed1\n\nfixed2")
        assert result is expected

    def test_check_fidelity_no_correction(self, mocker):
        mock_fidelity = mocker.MagicMock()
        expected = FidelityCheck(has_issues=False, issues="", recommendation="")
        mock_fidelity.check_fidelity.return_value = expected

        service = ReviewService(mocker.MagicMock(), mock_fidelity)
        chapter = Chapter(["orig1"], "ch.xhtml")
        # corrected is empty

        result = service.check_fidelity(chapter)

        mock_fidelity.check_fidelity.assert_called_once_with("orig1", "")
        assert result is expected


def test_fidelity_preserves_detailed_issue(mocker):
    llm = mocker.MagicMock()
    issue = FidelityCheck(has_issues=True, issues="A name was changed. " * 8, recommendation="Restore the name.")
    llm.check_fidelity.return_value = issue

    assert ReviewService(llm).check_fidelity(Chapter(["Original"])) is issue


def test_review_service_randomized_order_swaps_and_flips_verdict(mocker):
    import random

    mock_reviewer = mocker.MagicMock()
    mock_reviewer.review.return_value = ReviewVerdict(
        better="TEXT_A",
        reasoning="First text is smoother.",
        text_a_quality="Good",
        text_b_quality="Stiff",
        comparison="A is better.",
        recommendation="Fix B.",
    )
    rng = mocker.MagicMock(spec=random.Random)
    rng.random.return_value = 0.1  # triggers swap: (edited, original)

    service = ReviewService(mock_reviewer, randomize_order=True, rng=rng)
    chapter = Chapter(["orig"], "ch.xhtml")
    chapter.corrected = ["edited"]

    verdict = service.review(chapter)

    mock_reviewer.review.assert_called_once_with("edited", "orig")
    assert verdict.better == "TEXT_B"
    assert verdict.text_a_quality == "Stiff"
    assert verdict.text_b_quality == "Good"
