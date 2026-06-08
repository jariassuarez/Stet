"""EPUB parsing and serialization utilities."""

import html
import logging
import os
import tempfile
import zipfile
from xml.etree import ElementTree as ET

from bs4 import BeautifulSoup

from domain import Book, Chapter
from utils import natural_sort_key

logger = logging.getLogger(__name__)


class ChapterExtractor:
    """Extracts plain text paragraphs from HTML chapter files."""

    BLOCK_TAGS = {
        "p",
        "div",
        "center",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "blockquote",
        "section",
        "article",
        "header",
        "footer",
        "aside",
        "figure",
        "figcaption",
        "td",
        "th",
        "pre",
        "address",
        "fieldset",
        "form",
        "dt",
        "dd",
    }

    @classmethod
    def from_html(cls, html_file: str, source_path: str = "") -> Chapter:
        """Extract a Chapter from an HTML file."""
        logger.debug("Extracting chapter from %s", html_file)
        paragraphs = []
        with open(html_file, encoding="utf-8") as f:
            soup = BeautifulSoup(f, "html.parser")

        for elem in soup.find_all(["script", "style", "noscript"]):
            elem.decompose()

        for elem in soup.find_all(["br", "hr"]):
            elem.replace_with("\n")

        for elem in soup.find_all(cls.BLOCK_TAGS):
            elem.append("\n")

        body = soup.find("body")
        text = body.get_text() if body else soup.get_text()

        for line in text.split("\n"):
            line = line.strip()
            if line:
                paragraphs.append(line)

        logger.debug("Extracted %d paragraph(s) from %s", len(paragraphs), html_file)
        return Chapter(paragraphs, source_path)


class ChapterHtmlSerializer:
    """Serializes a Chapter back to XHTML."""

    @staticmethod
    def serialize(chapter: Chapter) -> str:
        """Serialize a chapter to a minimal XHTML document."""
        lines = chapter.corrected if chapter.corrected else chapter.paragraphs
        body = "\n".join(f"    <p>{html.escape(p)}</p>" for p in lines)
        return (
            "<!DOCTYPE html>\n"
            '<html xmlns="http://www.w3.org/1999/xhtml">\n'
            "<head>\n"
            '    <meta charset="utf-8"/>\n'
            "</head>\n"
            "<body>\n"
            f"{body}\n"
            "</body>\n"
            "</html>"
        )


class EpubParser:
    """Parses an EPUB archive into a Book domain object."""

    @staticmethod
    def _find_opf_path(container_xml: str) -> str | None:
        """Locate the OPF package path inside container.xml."""
        try:
            tree = ET.parse(container_xml)
        except ET.ParseError:
            logger.debug("Failed to parse container.xml: %s", container_xml)
            return None
        root = tree.getroot()
        ns = {"container": "urn:oasis:names:tc:opendocument:xmlns:container"}
        rootfile = root.find(".//container:rootfile", ns)
        if rootfile is not None:
            return rootfile.get("full-path")
        rootfile = root.find(".//rootfile")
        if rootfile is not None:
            return rootfile.get("full-path")
        logger.debug("No rootfile found in container.xml")
        return None

    @staticmethod
    def _parse_opf(opf_path: str) -> tuple[dict[str, str], list[str]]:
        """Parse the OPF manifest and spine."""
        try:
            tree = ET.parse(opf_path)
        except ET.ParseError:
            logger.debug("Failed to parse OPF: %s", opf_path)
            return {}, []
        root = tree.getroot()
        ns = {"opf": "http://www.idpf.org/2007/opf"}

        manifest = root.find("opf:manifest", ns)
        if manifest is None:
            manifest = root.find("manifest")

        manifest_map: dict[str, str] = {}
        if manifest is not None:
            items = manifest.findall("opf:item", ns)
            if not items:
                items = manifest.findall("item")
            for item in items:
                item_id = item.get("id")
                href = item.get("href")
                if item_id and href:
                    manifest_map[item_id] = href

        spine = root.find("opf:spine", ns)
        if spine is None:
            spine = root.find("spine")

        spine_refs: list[str] = []
        if spine is not None:
            itemrefs = spine.findall("opf:itemref", ns)
            if not itemrefs:
                itemrefs = spine.findall("itemref")
            for itemref in itemrefs:
                idref = itemref.get("idref")
                if idref:
                    spine_refs.append(idref)

        logger.debug("OPF parsed: %d manifest item(s), %d spine ref(s)", len(manifest_map), len(spine_refs))
        return manifest_map, spine_refs

    def parse(self, epub_file: str) -> Book:
        """Parse an EPUB file into a Book."""
        logger.debug("Parsing EPUB: %s", epub_file)
        book = Book()
        book.source_epub = epub_file
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(epub_file, "r") as zf:
                zf.extractall(tmpdir)
                logger.debug("Extracted %d file(s) to temp directory", len(zf.namelist()))

            ordered_files: list[str] = []
            container_path = os.path.join(tmpdir, "META-INF", "container.xml")
            if os.path.exists(container_path):
                opf_rel_path = self._find_opf_path(container_path)
                if opf_rel_path:
                    opf_path = os.path.join(tmpdir, opf_rel_path)
                    opf_dir = os.path.dirname(opf_rel_path)
                    manifest_map, spine_refs = self._parse_opf(opf_path)
                    for idref in spine_refs:
                        if idref in manifest_map:
                            href = manifest_map[idref]
                            full_href = os.path.normpath(os.path.join(opf_dir, href)).replace(os.sep, "/")
                            ordered_files.append(full_href)

            if ordered_files:
                html_files = [
                    os.path.join(tmpdir, f)
                    for f in ordered_files
                    if f.lower().endswith((".html", ".htm", ".xhtml"))
                ]
                logger.debug("Found %d HTML file(s) from spine", len(html_files))
            else:
                html_files = []
                for root, _, files in os.walk(tmpdir):
                    for fname in files:
                        if fname.lower().endswith((".html", ".htm", ".xhtml")):
                            html_files.append(os.path.join(root, fname))
                html_files.sort(key=lambda p: natural_sort_key(os.path.basename(p)))
                logger.debug("No spine found, discovered %d HTML file(s) manually", len(html_files))

            for html_file in html_files:
                rel_path = os.path.relpath(html_file, tmpdir)
                rel_path = os.path.normpath(rel_path).replace(os.sep, "/")
                chapter = ChapterExtractor.from_html(html_file, rel_path)
                book.chapters.append(chapter)

        logger.debug("Finished parsing EPUB with %d chapter(s)", len(book.chapters))
        return book
