import os
import zipfile

import pytest

from domain import Book, Chapter
from repository import EpubRepository


class TestEpubRepository:
    @pytest.fixture
    def repo(self):
        return EpubRepository()

    @pytest.fixture
    def sample_book(self, tmp_path):
        # Create a dummy EPUB to serve as source
        epub_path = tmp_path / "source.epub"
        with zipfile.ZipFile(epub_path, "w") as zf:
            zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr("chapter.xhtml", "<html><body><p>Original</p></body></html>")

        book = Book()
        book.source_epub = str(epub_path)
        book.chapters.append(Chapter(["Original paragraph."], "chapter.xhtml"))
        return book

    def test_save_copy(self, repo, sample_book, tmp_path):
        output_dir = str(tmp_path / "output")
        path = repo.save_copy(sample_book, output_dir)

        assert os.path.exists(path)
        assert os.path.basename(path) == "source.epub"
        assert os.path.dirname(path) == output_dir

    def test_save_copy_no_source(self, repo):
        book = Book()
        with pytest.raises(ValueError, match="No source EPUB set"):
            repo.save_copy(book, "/tmp")

    def test_replace_chapter_html(self, repo, sample_book, tmp_path):
        output_dir = str(tmp_path / "output")
        repo.save_copy(sample_book, output_dir)

        sample_book.chapters[0].corrected = ["Corrected paragraph."]
        repo.replace_chapter_html(sample_book, 0, output_dir)

        # Verify the EPUB was updated
        output_epub = os.path.join(output_dir, "source.epub")
        with zipfile.ZipFile(output_epub, "r") as zf:
            updated = zf.read("chapter.xhtml").decode("utf-8")

        assert "Corrected paragraph." in updated
        assert "Original paragraph." not in updated

    def test_replace_chapter_html_index_out_of_range(self, repo, sample_book, tmp_path):
        output_dir = str(tmp_path / "output")
        repo.save_copy(sample_book, output_dir)

        with pytest.raises(IndexError):
            repo.replace_chapter_html(sample_book, 99, output_dir)

    def test_replace_chapter_html_no_output_epub(self, repo, sample_book, tmp_path):
        output_dir = str(tmp_path / "nonexistent")
        os.makedirs(output_dir, exist_ok=True)

        with pytest.raises(FileNotFoundError):
            repo.replace_chapter_html(sample_book, 0, output_dir)

    def test_replace_preserves_other_files(self, repo, sample_book, tmp_path):
        # Add another file to the source EPUB
        source = sample_book.source_epub
        with zipfile.ZipFile(source, "a") as zf:
            zf.writestr("other.txt", "preserve me")

        output_dir = str(tmp_path / "output")
        repo.save_copy(sample_book, output_dir)

        sample_book.chapters[0].corrected = ["Updated."]
        repo.replace_chapter_html(sample_book, 0, output_dir)

        output_epub = os.path.join(output_dir, "source.epub")
        with zipfile.ZipFile(output_epub, "r") as zf:
            assert zf.read("other.txt").decode("utf-8") == "preserve me"
