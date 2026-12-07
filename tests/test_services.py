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


def test_review_service_chunks_long_chapter_and_short_circuits_on_rejection(mocker):
    mock_reviewer = mocker.MagicMock()
    pass_verdict = ReviewVerdict(
        better="TEXT_B",
        reasoning="Smooth.",
        text_a_quality="Stiff",
        text_b_quality="Fluent",
        comparison="B is better.",
        recommendation="",
    )
    fail_verdict = ReviewVerdict(
        better="TEXT_A",
        reasoning="Awkward.",
        text_a_quality="Natural",
        text_b_quality="Awkward",
        comparison="A is better.",
        recommendation="Smooth out chunk 2.",
    )
    mock_reviewer.review.side_effect = [pass_verdict, fail_verdict, pass_verdict]

    paragraphs = ["alpha " * 60, "beta " * 60, "gamma " * 60]
    chapter = Chapter(paragraphs, "big.xhtml")
    chapter.corrected = [f"E:{p}" for p in paragraphs]

    service = ReviewService(mock_reviewer, max_chunk_tokens=120)
    verdict = service.review(chapter)

    assert verdict is fail_verdict
    assert mock_reviewer.review.call_count == 2


def test_review_service_chunked_fidelity_offsets_flagged_paragraphs(mocker):
    mock_fidelity = mocker.MagicMock()
    ok = FidelityCheck(has_issues=False, issues="", recommendation="")
    bad = FidelityCheck(
        has_issues=True,
        issues="Number dropped.",
        recommendation="Restore the number.",
        issue_type="name_or_number",
        flagged_paragraphs=[0],
    )
    mock_fidelity.check_fidelity.side_effect = [ok, bad, ok]

    paragraphs = ["alpha " * 60, "beta " * 60, "gamma " * 60]
    chapter = Chapter(paragraphs, "big.xhtml")
    chapter.corrected = [f"E:{p}" for p in paragraphs]

    service = ReviewService(mocker.MagicMock(), mock_fidelity, max_chunk_tokens=120)
    result = service.check_fidelity(chapter)

    assert result.has_issues is True
    assert result.flagged_paragraphs == [1]
    assert mock_fidelity.check_fidelity.call_count == 2


def test_correction_service_targeted_feedback_only_reedits_flagged_chunk(mocker):
    mock_llm = mocker.MagicMock()
    mock_llm.correct_with_feedback.return_value = ["FIXED_GAMMA"]

    paragraphs = ["alpha " * 60, "beta " * 60, "gamma " * 60]
    chapter = Chapter(paragraphs, "big.xhtml")
    chapter.corrected = ["GOOD_ALPHA", "GOOD_BETA", "BAD_GAMMA"]

    service = CorrectionService(mock_llm, max_chunk_tokens=120)
    service.correct_with_feedback(chapter, "Restore number in paragraph 2.", flagged_paragraphs=[2])

    mock_llm.correct_with_feedback.assert_called_once_with(paragraphs[2], "Restore number in paragraph 2.")
    assert chapter.corrected == ["GOOD_ALPHA", "GOOD_BETA", "FIXED_GAMMA"]


def test_review_service_swaps_text_a_and_text_b_labels_in_prose_when_randomized(mocker):
    import random

    mock_reviewer = mocker.MagicMock()
    mock_reviewer.review.return_value = ReviewVerdict(
        text_a_quality="Fluent",
        text_b_quality="Stiff",
        comparison="TEXT A is much smoother than TEXT B.",
        better="TEXT_A",
        reasoning="TEXT_A preserves voice better than TEXT_B.",
        recommendation="Improve TEXT B pacing.",
    )
    rng = mocker.MagicMock(spec=random.Random)
    rng.random.return_value = 0.1  # triggers swap

    chapter = Chapter(["Orig."], "ch.xhtml")
    chapter.corrected = ["Edited."]
    service = ReviewService(mock_reviewer, randomize_order=True, rng=rng)
    verdict = service.review(chapter)

    assert verdict.better == "TEXT_B"
    assert verdict.comparison == "TEXT B is much smoother than TEXT A."
    assert verdict.reasoning == "TEXT_B preserves voice better than TEXT_A."
    assert verdict.recommendation == "Improve TEXT A pacing."
