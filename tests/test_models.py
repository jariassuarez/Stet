import pytest
from pydantic import ValidationError

from stet.models import CorrectedChapter, FidelityCheck, ReviewVerdict


def test_corrected_chapter_valid():
    cc = CorrectedChapter(paragraphs=["line1", "line2"])
    assert cc.paragraphs == ["line1", "line2"]


def test_corrected_chapter_empty():
    cc = CorrectedChapter(paragraphs=[])
    assert cc.paragraphs == []


def test_review_verdict_valid_text_b():
    rv = ReviewVerdict(
        text_a_quality="Poor",
        text_b_quality="Good",
        comparison="Better",
        better="TEXT_B",
        reasoning="It reads more naturally.",
        recommendation="Improve sentence flow and remove redundancy.",
    )
    assert rv.better == "TEXT_B"


def test_review_verdict_valid_text_a():
    rv = ReviewVerdict(
        text_a_quality="Good",
        text_b_quality="Poor",
        comparison="Worse",
        better="TEXT_A",
        reasoning="Text A is more faithful.",
        recommendation="Preserve original phrasing and tone.",
    )
    assert rv.better == "TEXT_A"


def test_review_verdict_invalid_better():
    with pytest.raises(ValidationError):
        ReviewVerdict(
            text_a_quality="Good",
            text_b_quality="Good",
            comparison="Same",
            better="BOTH",  # invalid
            reasoning="They are equal.",
            recommendation="",
        )


def test_fidelity_check_with_issues():
    fc = FidelityCheck(has_issues=True, issues="Names were changed.", recommendation="Restore original names.")
    assert fc.has_issues is True
    assert fc.issues == "Names were changed."
    assert fc.recommendation == "Restore original names."


def test_fidelity_check_clean():
    fc = FidelityCheck(has_issues=False, issues="", recommendation="")
    assert fc.has_issues is False
    assert fc.issues == ""
    assert fc.recommendation == ""


def test_review_verdict_defaults():
    rv = ReviewVerdict(
        better="TEXT_B",
        text_a_quality="",
        text_b_quality="",
        comparison="",
        reasoning="",
        recommendation="",
    )
    assert rv.text_a_quality == ""
    assert rv.text_b_quality == ""
    assert rv.comparison == ""
    assert rv.reasoning == ""
    assert rv.recommendation == ""
