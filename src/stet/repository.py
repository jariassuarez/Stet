"""Atomically save corrected EPUBs without rewriting their source files."""

import logging
import shutil
import zipfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from tempfile import NamedTemporaryFile

from stet.domain import Book
from stet.epub import ChapterHtmlSerializer, EpubParser, language_to_bcp47, update_opf_language

logger = logging.getLogger(__name__)


@contextmanager
def temporary_output(destination: Path) -> Iterator[Path]:
    """Stage an update beside its destination and publish it when complete."""
    with NamedTemporaryFile(dir=destination.parent, prefix=".stet-", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


class EpubRepository:
    """Manages EPUB copies and chapter updates."""

    @staticmethod
    def output_path(book: Book, output_dir: str) -> Path:
        if not book.source_epub:
            raise ValueError("No source EPUB set.")
        source = Path(book.source_epub)
        destination = Path(output_dir) / source.name
        if destination.resolve() == source.resolve() or (destination.exists() and destination.samefile(source)):
            raise ValueError("Output EPUB must be separate from the source EPUB")
        return destination

    def save_copy(self, book: Book, output_dir: str) -> str:
        """Atomically copy the source EPUB to the output directory."""
        destination = self.output_path(book, output_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with temporary_output(destination) as temporary:
            shutil.copy2(book.source_epub, temporary)
        logger.debug("Copied source EPUB to %s", destination)
        return str(destination)

    def replace_chapter_html(self, book: Book, chapter_index: int, output_dir: str) -> None:
        """Replace one chapter in the output EPUB."""
        if not 0 <= chapter_index < len(book.chapters):
            raise IndexError(f"Chapter index {chapter_index} out of range")
        self.replace_chapters(book, [chapter_index], output_dir)

    def replace_chapters(
        self,
        book: Book,
        chapter_indices: Iterable[int],
        output_dir: str,
        *,
        fresh_copy: bool = False,
        bilingual: bool = False,
        target_language: str | None = None,
        pending_translations: Iterable[int] = (),
    ) -> None:
        """Apply selected chapter decisions together, including restoring rejected edits."""
        indices = list(chapter_indices)
        pending = set(pending_translations)
        for index in [*indices, *pending]:
            if not 0 <= index < len(book.chapters):
                raise IndexError(f"Chapter index {index} out of range")
        destination = self.output_path(book, output_dir)
        baseline = Path(book.source_epub) if fresh_copy else destination
        if not baseline.is_file():
            label = "Source EPUB" if fresh_copy else "Output EPUB"
            raise FileNotFoundError(f"{label} not found: {baseline}")

        chapters = {book.chapters[index].source_path: book.chapters[index] for index in indices}
        notices = {book.chapters[i].source_path: i for i in pending}
        if not chapters and not notices:
            if fresh_copy:
                self.save_copy(book, output_dir)
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not any(chapter.corrected and chapter.corrected != chapter.paragraphs for chapter in chapters.values()):
            target_language = None
        lang_code = language_to_bcp47(target_language) if target_language else None
        if target_language and lang_code is None:
            logger.warning("Unrecognized language %r; skipping OPF <dc:language> update", target_language)

        with (
            temporary_output(destination) as temporary,
            zipfile.ZipFile(book.source_epub) as source,
            zipfile.ZipFile(baseline) as current,
            zipfile.ZipFile(temporary, "w") as updated,
        ):
            missing = (chapters.keys() | notices.keys()) - set(current.namelist())
            if missing:
                raise ValueError(f"Chapter(s) missing from output EPUB: {', '.join(sorted(missing))}")

            if current.namelist() != source.namelist():
                raise ValueError("Output EPUB archive entries differ from the source EPUB")

            opf_path = EpubParser.find_opf_archive_path(source)
            mutable_paths = {chapter.source_path for chapter in book.chapters}
            if opf_path is not None:
                mutable_paths.add(opf_path)
            for entry in current.infolist():
                if entry.filename not in mutable_paths and entry.CRC != source.getinfo(entry.filename).CRC:
                    raise ValueError(f"Output EPUB contains changed book resources: {entry.filename}")

            updated.comment = current.comment
            for entry in current.infolist():
                chapter = chapters.get(entry.filename)
                if entry.filename in notices:
                    content = ChapterHtmlSerializer.pending_translation(
                        source.read(entry.filename), entry.filename, notices[entry.filename]
                    )
                    updated.writestr(copy(entry), content)
                elif chapter is not None:
                    content = ChapterHtmlSerializer.update(source.read(entry.filename), chapter, bilingual=bilingual)
                    updated.writestr(copy(entry), content)
                elif opf_path is not None and lang_code is not None and entry.filename == opf_path:
                    updated.writestr(copy(entry), update_opf_language(source.read(entry.filename), lang_code))
                else:
                    with (
                        current.open(entry) as original,
                        updated.open(copy(entry), "w", force_zip64=entry.file_size > zipfile.ZIP64_LIMIT) as new_entry,
                    ):
                        shutil.copyfileobj(original, new_entry)
            shutil.copymode(baseline, temporary)
