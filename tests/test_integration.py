import os
import zipfile
from unittest.mock import MagicMock

import pytest

from stet.epub import EpubParser
from stet.pipeline import BookCorrectionPipeline
from stet.repository import EpubRepository
from stet.services import CorrectionService, ReviewService


@pytest.mark.integration
class TestFullPipeline:
    def test_end_to_end_with_mock_llm(self, minimal_epub_path, tmp_path):
        """Test the full pipeline with a real EPUB and mocked LLM."""
        from stet.models import FidelityCheck, ReviewVerdict

        # Parse the real EPUB
        parser = EpubParser()
        book = parser.parse(minimal_epub_path)
        assert len(book.chapters) == 2

        # Mock LLM
        mock_llm = MagicMock()
        mock_llm.correct.side_effect = [
            [book.chapters[0].paragraphs[0], "It was a bright and sunny morning.", *book.chapters[0].paragraphs[2:]],
            [
                book.chapters[1].paragraphs[0],
                "The evening stars revealed the secret.",
                *book.chapters[1].paragraphs[2:],
            ],
        ]
        mock_llm.review.return_value = ReviewVerdict(
            better="TEXT_B",
            reasoning="Improved.",
            text_a_quality="Poor",
            text_b_quality="Good",
            comparison="Better.",
            recommendation="Improve flow.",
        )
        mock_llm.check_fidelity.return_value = FidelityCheck(has_issues=False, issues="", recommendation="")

        # Build services
        correction = CorrectionService(mock_llm)
        review = ReviewService(mock_llm, mock_llm)
        repo = EpubRepository()

        output_dir = str(tmp_path / "output")
        saved = repo.save_copy(book, output_dir)

        pipeline = BookCorrectionPipeline(
            correction_service=correction,
            review_service=review,
            repository=repo,
            max_workers=1,
            opinion=True,
            fidelity=True,
            output_dir=output_dir,
        )

        pipeline.run(book)

        # Verify output EPUB exists
        assert os.path.exists(saved)

        # Verify chapters were updated inside the EPUB
        with zipfile.ZipFile(saved, "r") as zf:
            ch1 = zf.read("OEBPS/chapter1.xhtml").decode("utf-8")
            ch2 = zf.read("OEBPS/chapter2.xhtml").decode("utf-8")

        assert "It was a bright and sunny morning." in ch1
        assert "The evening stars revealed the secret." in ch2
        assert "dark and stormy" not in ch1

    def test_end_to_end_no_opinion(self, minimal_epub_path, tmp_path):
        """Test pipeline without review step."""
        parser = EpubParser()
        book = parser.parse(minimal_epub_path)

        mock_llm = MagicMock()
        mock_llm.correct.side_effect = [
            ["Fixed chapter 1.", *book.chapters[0].paragraphs[1:]],
            ["Fixed chapter 2.", *book.chapters[1].paragraphs[1:]],
        ]

        correction = CorrectionService(mock_llm)
        review = ReviewService(mock_llm, mock_llm)
        repo = EpubRepository()

        output_dir = str(tmp_path / "output")
        repo.save_copy(book, output_dir)

        pipeline = BookCorrectionPipeline(
            correction_service=correction,
            review_service=review,
            repository=repo,
            max_workers=1,
            opinion=False,
            fidelity=False,
            output_dir=output_dir,
        )

        pipeline.run(book)

        mock_llm.review.assert_not_called()

        output_epub = os.path.join(output_dir, "minimal.epub")
        with zipfile.ZipFile(output_epub, "r") as zf:
            ch1 = zf.read("OEBPS/chapter1.xhtml").decode("utf-8")
        assert "Fixed chapter 1." in ch1

    def test_end_to_end_with_re_correction(self, minimal_epub_path, tmp_path):
        """Test that re-correction happens when review says TEXT_A."""
        from stet.models import ReviewVerdict

        parser = EpubParser()
        book = parser.parse(minimal_epub_path)

        mock_llm = MagicMock()
        mock_llm.correct.return_value = ["First attempt.", *book.chapters[0].paragraphs[1:]]
        mock_llm.correct_with_feedback.return_value = ["Second attempt.", *book.chapters[0].paragraphs[1:]]
        mock_llm.review.return_value = ReviewVerdict(
            better="TEXT_A",
            reasoning="Names were changed.",
            text_a_quality="Good",
            text_b_quality="Poor",
            comparison="Worse.",
            recommendation="Preserve original names.",
        )

        correction = CorrectionService(mock_llm)
        review = ReviewService(mock_llm, mock_llm)
        repo = EpubRepository()

        output_dir = str(tmp_path / "output")
        repo.save_copy(book, output_dir)

        pipeline = BookCorrectionPipeline(
            correction_service=correction,
            review_service=review,
            repository=repo,
            max_workers=1,
            opinion=True,
            fidelity=True,
            output_dir=output_dir,
        )

        # Run only first chapter to keep test focused
        pipeline.run(book, initial=0, final=1)

        # Review always says ORIGINAL, so 2 re-corrections happen before giving up
        assert mock_llm.correct_with_feedback.call_count == 2

    def test_epub_roundtrip_structure_preserved(self, minimal_epub_path, tmp_path):
        """Ensure the output EPUB preserves non-chapter files."""
        from stet.models import FidelityCheck, ReviewVerdict

        parser = EpubParser()
        book = parser.parse(minimal_epub_path)

        mock_llm = MagicMock()
        mock_llm.correct.side_effect = [
            ["Updated.", *book.chapters[0].paragraphs[1:]],
            ["Updated too.", *book.chapters[1].paragraphs[1:]],
        ]
        mock_llm.review.return_value = ReviewVerdict(
            better="TEXT_B",
            reasoning="Fine.",
            text_a_quality="Poor",
            text_b_quality="Good",
            comparison="Better.",
            recommendation="Improve flow.",
        )
        mock_llm.check_fidelity.return_value = FidelityCheck(has_issues=False, issues="", recommendation="")

        correction = CorrectionService(mock_llm)
        review = ReviewService(mock_llm, mock_llm)
        repo = EpubRepository()

        output_dir = str(tmp_path / "output")
        repo.save_copy(book, output_dir)

        pipeline = BookCorrectionPipeline(
            correction_service=correction,
            review_service=review,
            repository=repo,
            max_workers=1,
            opinion=True,
            fidelity=True,
            output_dir=output_dir,
        )
        pipeline.run(book)

        output_epub = os.path.join(output_dir, "minimal.epub")
        with zipfile.ZipFile(output_epub, "r") as zf:
            names = zf.namelist()
            assert "mimetype" in names
            assert "META-INF/container.xml" in names
            assert "OEBPS/content.opf" in names

    def test_fixture_epub_from_file(self, fixtures_dir, tmp_path):
        """Test using the pre-built fixture EPUB file."""
        from stet.models import FidelityCheck, ReviewVerdict

        epub_path = os.path.join(fixtures_dir, "minimal.epub")
        assert os.path.exists(epub_path), "Fixture EPUB should exist"

        parser = EpubParser()
        book = parser.parse(epub_path)
        assert len(book.chapters) == 2

        mock_llm = MagicMock()
        mock_llm.correct.side_effect = [
            ["Fixture chapter 1 corrected.", *book.chapters[0].paragraphs[1:]],
            ["Fixture chapter 2 corrected.", *book.chapters[1].paragraphs[1:]],
        ]
        mock_llm.review.return_value = ReviewVerdict(
            better="TEXT_B",
            reasoning="Good.",
            text_a_quality="Poor",
            text_b_quality="Good",
            comparison="Better.",
            recommendation="Improve flow.",
        )
        mock_llm.check_fidelity.return_value = FidelityCheck(has_issues=False, issues="", recommendation="")

        correction = CorrectionService(mock_llm)
        review = ReviewService(mock_llm, mock_llm)
        repo = EpubRepository()

        output_dir = str(tmp_path / "fixture_output")
        repo.save_copy(book, output_dir)

        pipeline = BookCorrectionPipeline(
            correction_service=correction,
            review_service=review,
            repository=repo,
            max_workers=1,
            opinion=True,
            fidelity=True,
            output_dir=output_dir,
        )
        pipeline.run(book)

        output_epub = os.path.join(output_dir, "minimal.epub")
        with zipfile.ZipFile(output_epub, "r") as zf:
            ch1 = zf.read("OEBPS/chapter1.xhtml").decode("utf-8")
        assert "Fixture chapter 1 corrected." in ch1


@pytest.mark.integration
@pytest.mark.parametrize("fresh_copy", [True, False])
def test_excluded_chapter_is_unchanged_in_output(minimal_epub_path, tmp_path, fresh_copy):
    book = EpubParser().parse(minimal_epub_path)
    repo = EpubRepository()
    output_dir = str(tmp_path / "out")
    dest = repo.output_path(book, output_dir)
    excluded_path = book.chapters[1].source_path
    if not fresh_copy:
        book.chapters[1].corrected = ["An earlier edit", *book.chapters[1].paragraphs[1:]]
        repo.replace_chapters(book, [1], output_dir, fresh_copy=True)
    with zipfile.ZipFile(minimal_epub_path if fresh_copy else dest) as baseline:
        excluded_bytes = baseline.read(excluded_path)
    editor = MagicMock()
    editor.correct.return_value = ["A new edit", *book.chapters[0].paragraphs[1:]]
    pipeline = BookCorrectionPipeline(
        CorrectionService(editor),
        ReviewService(editor, editor),
        repo,
        opinion=False,
        fidelity=False,
        output_dir=output_dir,
        fresh_copy=fresh_copy,
    )
    pipeline.run(book, excluded=[1])
    editor.correct.assert_called_once()
    with zipfile.ZipFile(dest) as generated:
        assert generated.read(excluded_path) == excluded_bytes
        assert b"A new edit" in generated.read(book.chapters[0].source_path)
