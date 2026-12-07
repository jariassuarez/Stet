import pytest

from stet.chunking import chunk_paragraph_ranges, chunk_paragraphs, format_chunk_with_context
from stet.domain import Chapter
from stet.services import CorrectionService


def test_chunk_paragraphs_keeps_small_chapter_in_one_chunk():
    paragraphs = ["Short one.", "Short two.", "Short three."]
    assert chunk_paragraphs(paragraphs, max_tokens=500) == [paragraphs]


def test_chunk_paragraphs_splits_large_chapter_at_paragraph_boundaries():
    paragraphs = ["word " * 80 for _ in range(5)]  # ~100 tokens each
    chunks = chunk_paragraphs(paragraphs, max_tokens=220)
    assert len(chunks) == 3
    assert [p for chunk in chunks for p in chunk] == paragraphs


def test_chunk_paragraph_ranges_match_chunks():
    paragraphs = ["word " * 80 for _ in range(5)]
    ranges = chunk_paragraph_ranges(paragraphs, max_tokens=220)
    assert ranges == [(0, 2), (2, 4), (4, 5)]
    assert [paragraphs[start:end] for start, end in ranges] == chunk_paragraphs(paragraphs, max_tokens=220)
    assert chunk_paragraph_ranges([], max_tokens=100) == []


def test_chunk_paragraphs_handles_empty_and_invalid():
    assert chunk_paragraphs([], max_tokens=100) == []
    with pytest.raises(ValueError, match="at least 1"):
        chunk_paragraphs(["a"], max_tokens=0)


def test_format_chunk_with_context():
    assert format_chunk_with_context(["p1", "p2"], []) == "p1\n\np2"
    formatted = format_chunk_with_context(["p3", "p4"], ["p1", "p2"])
    assert "p1\n\np2" in formatted
    assert "p3\n\np4" in formatted
    assert "read only" in formatted.lower()


def test_correction_service_chunks_and_stitches_large_chapter(mocker):
    mock_llm = mocker.MagicMock()
    mock_llm.correct.side_effect = lambda text: [f"E:{p}" for p in text.split("\n\n")]

    paragraphs = ["alpha " * 60, "beta " * 60, "gamma " * 60]
    chapter = Chapter(paragraphs, "big.xhtml")
    service = CorrectionService(mock_llm, max_chunk_tokens=120)
    service.correct(chapter)

    assert mock_llm.correct.call_count == 3
    assert chapter.corrected == [f"E:{p}" for p in paragraphs]


def test_correction_service_passes_previous_chunk_overlap_context(mocker):
    seen_inputs: list[str] = []

    def fake_correct(text: str) -> list[str]:
        seen_inputs.append(text)
        marker = "[Chapter text to edit — return one entry per paragraph below]\n"
        body = text.split(marker, 1)[1] if marker in text else text
        return [f"E:{p}" for p in body.split("\n\n")]

    mock_llm = mocker.MagicMock()
    mock_llm.correct.side_effect = fake_correct

    paragraphs = ["alpha " * 60, "beta " * 60, "gamma " * 60]
    chapter = Chapter(paragraphs, "big.xhtml")
    service = CorrectionService(mock_llm, max_chunk_tokens=120, chunk_overlap=1)
    service.correct(chapter)

    assert len(seen_inputs) == 3
    assert seen_inputs[0] == paragraphs[0]
    assert paragraphs[0] in seen_inputs[1] and paragraphs[1] in seen_inputs[1]
    assert paragraphs[1] in seen_inputs[2] and paragraphs[2] in seen_inputs[2]
    assert chapter.corrected == [f"E:{p}" for p in paragraphs]
