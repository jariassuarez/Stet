import os
import zipfile
from pathlib import Path

import pytest

from stet.domain import Book, Chapter
from stet.repository import EpubRepository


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

    def test_replace_chapters_rejects_negative_and_out_of_range_indices(self, repo, sample_book, tmp_path):
        output_dir = str(tmp_path / "output")
        output = Path(repo.save_copy(sample_book, output_dir))
        previous = output.read_bytes()

        with pytest.raises(IndexError, match="-1"):
            repo.replace_chapters(sample_book, [-1], output_dir)
        with pytest.raises(IndexError):
            repo.replace_chapters(sample_book, [1], output_dir)
        with pytest.raises(IndexError, match="-1"):
            repo.replace_chapters(sample_book, (index for index in [-1]), output_dir)

        assert output.read_bytes() == previous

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


def test_failed_archive_write_leaves_previous_output_untouched(tmp_path, minimal_epub_path):
    from stet.epub import EpubParser

    repository = EpubRepository()
    book = EpubParser().parse(minimal_epub_path)
    output_dir = tmp_path / "out"
    output = output_dir / "minimal.epub"
    repository.save_copy(book, str(output_dir))
    previous = output.read_bytes()
    book.chapters[0].corrected = ["Corrected title.", *book.chapters[0].paragraphs[1:]]
    book.chapters[1].corrected = ["Incorrect paragraph count."]

    with pytest.raises(ValueError, match="different paragraph count"):
        repository.replace_chapters(book, [0, 1], str(output_dir), fresh_copy=True)

    assert output.read_bytes() == previous
    assert list(output_dir.iterdir()) == [output]


def test_update_restores_rejected_chapter_and_retains_unselected_edit(tmp_path, minimal_epub_path):
    from stet.epub import EpubParser

    repository = EpubRepository()
    book = EpubParser().parse(minimal_epub_path)
    output_dir = str(tmp_path / "out")
    output = repository.save_copy(book, output_dir)
    for chapter in book.chapters:
        chapter.corrected = ["An edited heading.", *chapter.paragraphs[1:]]
    repository.replace_chapters(book, range(2), output_dir)
    with zipfile.ZipFile(output) as archive:
        previous_second = archive.read(book.chapters[1].source_path)
        assert b"An edited heading." in previous_second

    book.chapters[0].corrected = []
    repository.replace_chapters(book, [0], output_dir)
    with zipfile.ZipFile(output) as archive, zipfile.ZipFile(minimal_epub_path) as source:
        first, second = [chapter.source_path for chapter in book.chapters]
        assert archive.read(first) == source.read(first)
        assert archive.read(second) == previous_second


def test_replace_chapters_updates_opf_language_metadata(tmp_path, minimal_epub_path):
    from stet.epub import EpubParser

    repository = EpubRepository()
    book = EpubParser().parse(minimal_epub_path)
    book.chapters[0].corrected = ["Editado.", *book.chapters[0].paragraphs[1:]]
    output_dir = str(tmp_path / "out")

    repository.replace_chapters(book, [0], output_dir, fresh_copy=True, target_language="Spanish")
    dest = repository.output_path(book, output_dir)
    with zipfile.ZipFile(dest) as archive:
        opf_path = EpubParser.find_opf_archive_path(archive)
        assert opf_path is not None
        opf_text = archive.read(opf_path).decode("utf-8")
        assert ">es<" in opf_text

    # Subsequent --no-copy update without target_language must not fail OPF CRC verification
    book.chapters[1].corrected = ["Segundo editado.", *book.chapters[1].paragraphs[1:]]
    repository.replace_chapters(book, [1], output_dir, fresh_copy=False)
    with zipfile.ZipFile(dest) as archive:
        assert b"Segundo editado." in archive.read(book.chapters[1].source_path)
