"""Persistence layer for saving corrected EPUB files."""

import logging
import os
import shutil
import zipfile

from domain import Book
from epub import ChapterHtmlSerializer

logger = logging.getLogger(__name__)


class EpubRepository:
    """Manages EPUB file copies and in-place chapter updates."""

    def save_copy(self, book: Book, output_dir: str) -> str:
        """Copy the source EPUB to the output directory."""
        if not book.source_epub:
            raise ValueError("No source EPUB set.")
        os.makedirs(output_dir, exist_ok=True)
        dest = os.path.join(output_dir, os.path.basename(book.source_epub))
        shutil.copy2(book.source_epub, dest)
        logger.debug("Copied source EPUB to %s", dest)
        return dest

    def replace_chapter_html(self, book: Book, chapter_index: int, output_dir: str) -> None:
        """Replace a single chapter's HTML inside the output EPUB."""
        if chapter_index < 0 or chapter_index >= len(book.chapters):
            raise IndexError(f"Chapter index {chapter_index} out of range")

        chapter = book.chapters[chapter_index]
        html_content = ChapterHtmlSerializer.serialize(chapter)

        output_epub = os.path.join(output_dir, os.path.basename(book.source_epub))
        if not os.path.exists(output_epub):
            raise FileNotFoundError(f"Output EPUB not found: {output_epub}")

        temp_epub = output_epub + ".tmp"
        with (
            zipfile.ZipFile(output_epub, "r") as zin,
            zipfile.ZipFile(temp_epub, "w", zipfile.ZIP_DEFLATED) as zout,
        ):
                for item in zin.infolist():
                    if item.filename == chapter.source_path:
                        zout.writestr(item, html_content.encode("utf-8"))
                        logger.debug("Replaced %s in EPUB (%d bytes)", item.filename, len(html_content))
                    else:
                        zout.writestr(item, zin.read(item.filename))
        os.replace(temp_epub, output_epub)
