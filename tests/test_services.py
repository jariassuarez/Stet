import threading

import pytest

from stet.domain import Chapter
from stet.llm import RequestCancelledError
from stet.models import FidelityCheck, ReviewVerdict
from stet.services import CorrectionService, ReviewService, _localize_chunk_feedback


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

        assert mock_reviewer.review.call_args_list == [
            mocker.call("orig1", "fixed1"),
            mocker.call("orig2", "fixed2"),
        ]
        assert result.better == "TEXT_B"
        assert chapter.corrected == ["fixed1", "fixed2"]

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


def test_review_service_selects_each_paragraph_independently(mocker):
    mock_reviewer = mocker.MagicMock()
    edit_wins = ReviewVerdict(
        better="TEXT_B",
        reasoning="Smooth.",
        text_a_quality="Stiff",
        text_b_quality="Fluent",
        comparison="B is better.",
        recommendation="",
    )
    orig_wins = ReviewVerdict(
        better="TEXT_A",
        reasoning="Awkward.",
        text_a_quality="Natural",
        text_b_quality="Awkward",
        comparison="A is better.",
        recommendation="Keep original phrasing.",
    )
    # Paragraph 0: edit wins; Paragraph 1: original wins; Paragraph 2: unchanged (skipped);
    # Paragraph 3: removed watermark (skipped); Paragraph 4: edit wins.
    mock_reviewer.review.side_effect = [edit_wins, orig_wins, edit_wins]

    chapter = Chapter(["orig0", "orig1", "same2", "watermark3", "orig4"], "ch.xhtml")
    chapter.corrected = ["edit0", "edit1", "same2", "", "edit4"]

    service = ReviewService(mock_reviewer)
    verdict = service.review(chapter)

    assert mock_reviewer.review.call_args_list == [
        mocker.call("orig0", "edit0"),
        mocker.call("orig1", "edit1"),
        mocker.call("orig4", "edit4"),
    ]
    assert chapter.corrected == ["edit0", "orig1", "same2", "", "edit4"]
    assert verdict.better == "TEXT_B"
    assert "2 edited" in verdict.comparison
    assert "1 original" in verdict.comparison


def test_review_service_chunked_fidelity_aggregates_all_chunks_and_offsets_flagged_paragraphs(mocker):
    mock_fidelity = mocker.MagicMock()
    ok = FidelityCheck(has_issues=False, issues="", recommendation="")
    bad_1 = FidelityCheck(
        has_issues=True,
        issues="Number dropped.",
        recommendation="Restore the number.",
        issue_type="name_or_number",
        flagged_paragraphs=[0],
    )
    bad_2 = FidelityCheck(
        has_issues=True,
        issues="Name changed.",
        recommendation="Keep original name.",
        issue_type="name_or_number",
        flagged_paragraphs=[0],
    )
    mock_fidelity.check_fidelity.side_effect = [ok, bad_1, bad_2]

    paragraphs = ["alpha " * 60, "beta " * 60, "gamma " * 60]
    chapter = Chapter(paragraphs, "big.xhtml")
    chapter.corrected = [f"E:{p}" for p in paragraphs]

    service = ReviewService(mocker.MagicMock(), mock_fidelity, max_chunk_tokens=120)
    result = service.check_fidelity(chapter)

    assert result.has_issues is True
    assert result.flagged_paragraphs == [1, 2]
    assert mock_fidelity.check_fidelity.call_count == 3


def test_correction_service_targeted_feedback_only_reedits_flagged_chunk(mocker):
    mock_llm = mocker.MagicMock()
    mock_llm.correct_with_feedback.return_value = ["FIXED_GAMMA"]

    paragraphs = ["alpha " * 60, "beta " * 60, "gamma " * 60]
    chapter = Chapter(paragraphs, "big.xhtml")
    chapter.corrected = ["GOOD_ALPHA", "GOOD_BETA", "BAD_GAMMA"]

    service = CorrectionService(mock_llm, max_chunk_tokens=120)
    service.correct_with_feedback(chapter, "Restore number in paragraph 2.", flagged_paragraphs=[2])

    mock_llm.correct_with_feedback.assert_called_once_with(paragraphs[2], "Restore number in paragraph 0.")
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


def test_localize_chunk_feedback_strips_prefix_for_first_chunk():
    feedback = "Focus on paragraph(s) 1: Restore the number in paragraph 1."

    assert _localize_chunk_feedback(feedback, 0, 2, [1]) == "Restore the number in paragraph 1."


def test_localize_chunk_feedback_maps_later_chunk_indices_and_neutralizes_others():
    feedback = "Focus on paragraph(s) 0, 3: Compare with paragraph 0 and fix paragraph 3."

    assert (
        _localize_chunk_feedback(feedback, 2, 4, [1])
        == "Compare with paragraph outside this chunk and fix paragraph 1."
    )


def test_localize_chunk_feedback_does_not_leak_later_chunk_indices_into_first_chunk():
    feedback = "Focus on paragraph(s) 4: Restore the number in paragraph 4."

    localized = _localize_chunk_feedback(feedback, 0, 2, [])

    assert "4" not in localized


def test_correct_with_feedback_reedits_every_chunk_when_all_flags_are_out_of_range(mocker):
    mock_llm = mocker.MagicMock()
    mock_llm.correct_with_feedback.return_value = ["FIXED"]

    paragraphs = ["alpha " * 60, "beta " * 60, "gamma " * 60]
    chapter = Chapter(paragraphs, "big.xhtml")
    chapter.corrected = ["GOOD_ALPHA", "GOOD_BETA", "GOOD_GAMMA"]

    service = CorrectionService(mock_llm, max_chunk_tokens=120)
    service.correct_with_feedback(chapter, "Restore the number.", flagged_paragraphs=[-1, 3, 99])

    assert mock_llm.correct_with_feedback.call_count == 3


def test_correct_stops_before_next_chunk_when_cancelled(mocker):
    cancel = threading.Event()
    mock_llm = mocker.MagicMock()
    mock_llm.correct.side_effect = lambda _text: (cancel.set(), ["edited"])[1]

    paragraphs = ["alpha " * 60, "beta " * 60, "gamma " * 60]
    chapter = Chapter(paragraphs, "big.xhtml")
    service = CorrectionService(mock_llm, max_chunk_tokens=120, cancel_event=cancel)

    with pytest.raises(RequestCancelledError):
        service.correct(chapter)

    assert mock_llm.correct.call_count == 1


def test_review_stops_before_next_paragraph_when_cancelled(mocker):
    cancel = threading.Event()
    mock_reviewer = mocker.MagicMock()

    def _review(_text_a, _text_b):
        cancel.set()
        return ReviewVerdict(
            better="TEXT_B",
            reasoning="Good.",
            text_a_quality="Poor",
            text_b_quality="Good",
            comparison="Better.",
            recommendation="",
        )

    mock_reviewer.review.side_effect = _review
    chapter = Chapter(["orig1", "orig2"], "ch.xhtml")
    chapter.corrected = ["fixed1", "fixed2"]
    service = ReviewService(mock_reviewer, cancel_event=cancel)

    with pytest.raises(RequestCancelledError):
        service.review(chapter)

    assert mock_reviewer.review.call_count == 1


def test_check_fidelity_stops_before_next_chunk_when_cancelled(mocker):
    cancel = threading.Event()
    mock_fidelity = mocker.MagicMock()
    mock_fidelity.check_fidelity.side_effect = lambda _original, _corrected: (
        cancel.set(),
        FidelityCheck(has_issues=False, issues="", recommendation=""),
    )[1]

    paragraphs = ["alpha " * 60, "beta " * 60, "gamma " * 60]
    chapter = Chapter(paragraphs, "big.xhtml")
    chapter.corrected = [f"E:{p}" for p in paragraphs]
    service = ReviewService(mocker.MagicMock(), mock_fidelity, max_chunk_tokens=120, cancel_event=cancel)

    with pytest.raises(RequestCancelledError):
        service.check_fidelity(chapter)

    assert mock_fidelity.check_fidelity.call_count == 1


def test_progress_reports_aligned_chunks_and_review_choices_without_partial_publication(mocker):
    chapter = Chapter(["One", "Two", "Three"])
    model = mocker.MagicMock()
    model.correct.side_effect = [["First"], ["Two"], ["Third"]]
    model.review.return_value = ReviewVerdict(
        text_a_quality="", text_b_quality="", comparison="", better="TEXT_A", reasoning="", recommendation=""
    )
    updates = []

    def capture(source, start, values):
        assert source is chapter
        updates.append((start, values, list(source.corrected)))

    CorrectionService(model, max_chunk_tokens=1, on_progress=capture).correct(chapter)
    assert updates == [(0, ("First",), []), (1, ("Two",), []), (2, ("Third",), [])]
    updates.clear()
    before = list(chapter.corrected)
    ReviewService(model, on_progress=capture).review(chapter)
    assert updates == [(0, ("One",), before), (1, ("Two",), before), (2, ("Three",), before)]
    assert chapter.corrected == chapter.paragraphs
    updates.clear()
    model.correct.side_effect = [["misaligned"]]
    CorrectionService(model, on_progress=capture).correct(chapter)
    assert not updates


def test_retry_replaces_only_the_reedited_chunks_name_proposals():
    from stet.models import DiscoveredName, NamedChapter

    class Editor:
        def edit_paragraphs(self, paragraphs, previous, feedback):
            name = paragraphs[0].split()[0]
            proposals = [] if feedback else [DiscoveredName(kind="character", source=name, target=name)]
            return NamedChapter(paragraphs=paragraphs, names=proposals)

    service = CorrectionService(Editor(), max_chunk_tokens=1)
    chapter = Chapter(["Mira walked home.", "Clara walked home."])
    service.correct(chapter)
    assert chapter.proposed_names == {"Mira": "Mira", "Clara": "Clara"}
    service.correct_with_feedback(chapter, "Retry", flagged_paragraphs=[1])
    assert chapter.proposed_names == {"Mira": "Mira"}
    service.correct_with_feedback(chapter, "Retry")
    assert chapter.proposed_names == {}
