"""EPUB parsing and serialization utilities."""

from __future__ import annotations

import html
import logging
import posixpath
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from difflib import SequenceMatcher
from io import BytesIO
from itertools import groupby
from pathlib import Path
from typing import IO, cast
from urllib.parse import unquote, urlsplit

from lxml import etree

from stet.domain import Book, Chapter
from stet.utils import natural_sort_key

logger = logging.getLogger(__name__)

_LANGUAGE_CODES: dict[str, str] = {
    "arabic": "ar",
    "chinese": "zh",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hebrew": "he",
    "hindi": "hi",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "norwegian": "no",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "spanish": "es",
    "swedish": "sv",
    "thai": "th",
    "turkish": "tr",
    "ukrainian": "uk",
    "brazilian portuguese": "pt-BR",
    "simplified chinese": "zh-Hans",
    "traditional chinese": "zh-Hant",
    "vietnamese": "vi",
}
_DC_NS = "http://purl.org/dc/elements/1.1/"
_BCP47_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8})*$")


def _format_bcp47(tag: str) -> str:
    parts = tag.split("-")
    formatted = [parts[0].lower()]
    for sub in parts[1:]:
        if len(sub) == 2 and sub.isalpha():
            formatted.append(sub.upper())
        elif len(sub) == 4 and sub.isalpha():
            formatted.append(sub.title())
        else:
            formatted.append(sub.lower())
    return "-".join(formatted)


def language_to_bcp47(language: str) -> str | None:
    """Map a common language name or BCP-47 tag (e.g. 'en', 'pt-BR', 'zh-Hans') to a BCP-47 tag."""
    cleaned = language.strip().lower()
    if not cleaned:
        return None
    if cleaned in _LANGUAGE_CODES:
        return _LANGUAGE_CODES[cleaned]
    normalized = cleaned.replace("_", "-")
    if _BCP47_RE.match(normalized):
        return _format_bcp47(normalized)
    return None


def translation_hint(source: str, target: str) -> bool | None:
    """Compare declared primary languages, leaving unknown languages to the guards."""
    src = language_to_bcp47(source)
    dst = language_to_bcp47(target)
    if not src or not dst or src in {"mul", "und", "zxx"}:
        return None
    return src.partition("-")[0] != dst.partition("-")[0]


def update_opf_language(opf_bytes: bytes, language_code: str) -> bytes:
    """Update (or add) <dc:language> inside an OPF XML document."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    tree = etree.parse(BytesIO(opf_bytes), parser)
    root = tree.getroot()
    if root is None:
        return opf_bytes
    lang_el = root.find(f".//{{{_DC_NS}}}language")
    if lang_el is not None:
        lang_el.text = language_code
    else:
        metadata = root.find(".//{*}metadata")
        if metadata is None:
            return opf_bytes
        created = etree.SubElement(metadata, f"{{{_DC_NS}}}language")
        created.text = language_code
    encoding = tree.docinfo.encoding or "UTF-8"
    return cast(bytes, etree.tostring(tree, encoding=encoding, method="xml", xml_declaration=True))


@dataclass(frozen=True)
class TextSlot:
    element: etree._Element
    attribute: str
    text: str

    @property
    def owner(self) -> etree._Element | None:
        """Tail text is part of the parent, outside the preceding element."""
        return self.element.getparent() if self.attribute == "tail" else self.element


_SPAN = re.compile(r"⟦([1-9][0-9]*):([^⟦⟧]*)⟧")


def _inline_owner(slot: TextSlot) -> etree._Element | None:
    node = slot.owner
    while node is not None:
        if isinstance(node.tag, str):
            tag = etree.QName(node).localname.lower()
            if tag in ChapterExtractor.BLOCK_TAGS:
                return None
            if tag == "ruby" or (tag == "a" and node.get("href")):
                return node
        node = node.getparent()
    return None


def _inline_groups(slots: list[TextSlot]) -> list[list[TextSlot]]:
    """Alternate ordinary text with numbered link labels and ruby bases, including empty gaps."""
    groups: list[list[TextSlot]] = [[]]
    for owner, run in groupby(slots, _inline_owner):
        group = list(run)
        # A marker cannot span paragraph boundaries or nested protected elements.
        if owner is not None and any(
            isinstance(child.tag, str)
            and etree.QName(child).localname.lower() in ChapterExtractor.BLOCK_TAGS | {"br", "hr", "ruby", "a"}
            for child in owner.iterdescendants()
        ):
            return [slots]
        if owner is None or not any(slot.text.strip() for slot in group):
            groups[-1].extend(group)
        else:
            groups.extend([group, []])
    return groups


def _mark_inline(text: str, slots: list[TextSlot]) -> str:
    if "⟦" in text or "⟧" in text:
        return text
    parts = []
    for i, group in enumerate(_inline_groups(slots)):
        part = "".join(slot.text for slot in group)
        parts.append(f"⟦{(i + 1) // 2}:{part}⟧" if i % 2 else part)
    return "".join(parts).strip()


def inline_phrases(text: str) -> list[str]:
    """Return numbered link and ruby labels in reading order."""
    return [label for _, label in _SPAN.findall(text)]


def inline_text(source: str, candidate: str) -> tuple[str, str] | None:
    """Check that the candidate preserves every marker in order, then expose only prose to guards."""
    if not any(c in source or c in candidate for c in "⟦⟧"):
        return source, candidate
    expected = _SPAN.findall(source)
    found = _SPAN.findall(candidate)
    if [n for n, _ in expected] != [n for n, _ in found] or any(not label.strip() for _, label in found):
        return None
    plain = _SPAN.sub(r"\2", source), _SPAN.sub(r"\2", candidate)
    if any(plain[0].count(c) != plain[1].count(c) for c in "⟦⟧"):
        return None
    return plain


@dataclass
class ChapterDocument:
    tree: etree._ElementTree
    xml: bool

    @classmethod
    def parse(cls, content: bytes, source_path: str) -> ChapterDocument:
        try:
            parser = etree.XMLParser(resolve_entities=False, no_network=True)
            return cls(etree.parse(BytesIO(content), parser), xml=True)
        except etree.XMLSyntaxError:
            if source_path.lower().endswith(".xhtml"):
                raise
            html_parser = etree.HTMLParser(no_network=True)
            return cls(etree.parse(BytesIO(content), html_parser), xml=False)

    def paragraphs(self) -> Iterator[tuple[str, list[TextSlot]]]:
        root = self.tree.getroot()
        if root is None:
            return
        body = next(root.iter("{*}body"), root)
        slots: list[TextSlot] = []
        for slot in ChapterExtractor.text_slots(body):
            if slot is not None:
                slots.append(slot)
                continue
            text = "".join(part.text for part in slots).strip()
            if text:
                yield text, slots
            slots = []
        text = "".join(part.text for part in slots).strip()
        if text:
            yield text, slots

    def render(self) -> bytes:
        encoding = self.tree.docinfo.encoding or "UTF-8"
        # lxml returns bytes for named encodings. "unicode" is only used
        # when explicitly requested by the caller.
        return cast(
            bytes,
            etree.tostring(
                self.tree,
                encoding=encoding,
                method="xml" if self.xml else "html",
                xml_declaration=self.xml,
            ),
        )


class ChapterExtractor:
    """Extract editable paragraphs while recording their markup boundaries."""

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
    def text_slots(cls, element: etree._Element) -> Iterator[TextSlot | None]:
        if not isinstance(element.tag, str):
            return
        tag = etree.QName(element).localname.lower()
        if tag in {"head", "script", "style", "noscript", "svg", "math", "rt", "rp", "rtc"}:
            return
        if tag in cls.BLOCK_TAGS or tag in {"br", "hr"}:
            yield None
        if element.text:
            yield TextSlot(element, "text", element.text)
        for child in element:
            if isinstance(child, etree._Entity):
                yield None
            else:
                yield from cls.text_slots(child)
            if child.tail:
                yield TextSlot(child, "tail", child.tail)
        if tag in cls.BLOCK_TAGS:
            yield None

    @classmethod
    def from_html(cls, html_file: str, source_path: str = "") -> Chapter:
        return cls.from_bytes(Path(html_file).read_bytes(), source_path or html_file, source_path)

    @staticmethod
    def from_bytes(content: bytes, filename: str, source_path: str, *, protect_inline: bool = False) -> Chapter:
        document = ChapterDocument.parse(content, filename)
        chapter = Chapter(
            [_mark_inline(text, slots) if protect_inline else text for text, slots in document.paragraphs()],
            source_path,
        )
        root = document.tree.getroot()
        if root is not None:
            chapter.source_language = root.get("{http://www.w3.org/XML/1998/namespace}lang") or root.get("lang") or ""
        return chapter


class ChapterHtmlSerializer:
    """Serializes a Chapter back to XHTML."""

    SOURCE_CONTAINER_TAGS = {"li", "td", "th", "dt", "dd"}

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

    @staticmethod
    def pending_translation(content: bytes, source_path: str, index: int) -> bytes:
        """Leave anchors and markup in place but show a retry notice instead of source prose."""
        document = ChapterDocument.parse(content, source_path)
        notice = f"⚠ Stet · /retry {index}"
        for _, slots in document.paragraphs():
            for slot in slots:
                setattr(slot.element, slot.attribute, notice)
                notice = ""
        return document.render()

    @staticmethod
    def update(content: bytes, chapter: Chapter, *, bilingual: bool = False) -> bytes:
        """Replace editable text in an existing document, preserving its elements."""
        if not chapter.corrected or chapter.corrected == chapter.paragraphs:
            return content

        document = ChapterDocument.parse(content, chapter.source_path)
        paragraphs = list(document.paragraphs())
        if len(paragraphs) != len(chapter.corrected):
            raise ValueError(f"Correction has a different paragraph count for {chapter.source_path}")

        bilingual_insertions: list[tuple[list[TextSlot], str]] = []
        for (original, slots), source, replacement in zip(
            paragraphs, chapter.paragraphs, chapter.corrected, strict=True
        ):
            if source == replacement:
                continue
            raw = "".join(slot.text for slot in slots)
            leading = raw[: len(raw) - len(raw.lstrip())]
            trailing = raw[len(raw.rstrip()) :]
            if source != original and _SPAN.search(source):
                if inline_text(source, replacement) is None:
                    raise ValueError("Keep the numbered markers around link and ruby text.")
                ChapterHtmlSerializer._replace_marked(slots, leading + replacement + trailing)
            else:
                ChapterHtmlSerializer._replace_slots(slots, raw, leading + replacement + trailing)
            if bilingual and replacement.strip() and original.strip() != replacement.strip():
                bilingual_insertions.append((slots, original))

        last_anchor: dict[etree._Element, etree._Element] = {}
        for slots, original in bilingual_insertions:
            ChapterHtmlSerializer._insert_bilingual_source(slots, original, last_anchor)
        return document.render()

    @staticmethod
    def _source_element(reference: etree._Element, original: str) -> etree._Element:
        ns = etree.QName(reference).namespace
        tag = f"{{{ns}}}p" if ns else "p"
        source_el = etree.Element(tag, {"class": "stet-source"})
        source_el.text = original
        return source_el

    @staticmethod
    def _move_tail(element: etree._Element, source_el: etree._Element) -> None:
        if element.tail:
            source_el.tail = element.tail
            element.tail = None

    @staticmethod
    def _insert_bilingual_source(
        slots: list[TextSlot], original: str, last_anchor: dict[etree._Element, etree._Element]
    ) -> None:
        anchor = slots[0].owner
        # Comments, processing instructions, and entities have a non-string
        # tag; walk up to the markup element that owns them.
        while anchor is not None and not isinstance(anchor.tag, str):
            anchor = anchor.getparent()
        body_fallback: etree._Element | None = None
        while anchor is not None:
            local = etree.QName(anchor).localname.lower()
            if local in ChapterExtractor.BLOCK_TAGS and local not in {"body", "html"}:
                break
            if local == "body":
                body_fallback = anchor
                anchor = None
                break
            anchor = anchor.getparent()
        if anchor is None:
            if body_fallback is None:
                return
            source_el = ChapterHtmlSerializer._source_element(body_fallback, original)
            end_slot = slots[-1]
            end_element = end_slot.element
            if end_element is body_fallback and end_slot.attribute == "text":
                body_fallback.insert(0, source_el)
                return
            top = end_element
            top_parent = top.getparent()
            while top_parent is not None and top_parent is not body_fallback:
                top = top_parent
                top_parent = top_parent.getparent()
            if top_parent is not body_fallback:
                body_fallback.append(source_el)
                return
            target = last_anchor.get(top, top)
            body_fallback.insert(list(body_fallback).index(target) + 1, source_el)
            if target is top and not (end_element is top and end_slot.attribute == "tail"):
                ChapterHtmlSerializer._move_tail(target, source_el)
            last_anchor[top] = source_el
            return
        local = etree.QName(anchor).localname.lower()
        source_el = ChapterHtmlSerializer._source_element(anchor, original)
        if local in ChapterHtmlSerializer.SOURCE_CONTAINER_TAGS:
            # Keep list items and table/description cells valid: a <p> cannot
            # be their sibling, so nest the source at the end of the container.
            previous_source = last_anchor.get(anchor)
            if previous_source is not None and previous_source.getparent() is anchor:
                anchor.insert(list(anchor).index(previous_source) + 1, source_el)
            else:
                anchor.append(source_el)
            last_anchor[anchor] = source_el
            return
        parent = anchor.getparent()
        if parent is None:
            return
        target = last_anchor.get(anchor, anchor)
        parent.insert(list(parent).index(target) + 1, source_el)
        if target is anchor:
            # The source must precede any loose text that follows the block.
            ChapterHtmlSerializer._move_tail(target, source_el)
        last_anchor[anchor] = source_el

    @staticmethod
    def _replace_marked(slots: list[TextSlot], replacement: str) -> None:
        groups = _inline_groups(slots)
        pieces = re.split(r"⟦[1-9][0-9]*:([^⟦⟧]*)⟧", replacement)
        for i, (group, piece) in enumerate(zip(groups, pieces, strict=True)):
            if group:
                ChapterHtmlSerializer._replace_slots(group, "".join(slot.text for slot in group), piece)
            elif piece:
                # A translation can introduce prose before or after a label at a paragraph edge.
                if i:
                    left = _inline_owner(groups[i - 1][-1])
                    assert left is not None
                    left.tail = piece
                else:
                    right = _inline_owner(groups[1][0])
                    assert right is not None
                    previous = right.getprevious()
                    if previous is not None:
                        previous.tail = piece
                    else:
                        parent = right.getparent()
                        if parent is None:
                            raise ValueError("Cannot insert text before root element")
                        parent.text = piece

    @staticmethod
    def _replace_slots(slots: list[TextSlot], text: str, replacement: str) -> None:
        # Keep equal runs in their original elements and distribute rewritten
        # spans among the elements they intersect.
        matcher = SequenceMatcher(None, text, replacement, autojunk=False)
        pieces: list[list[str]] = [[] for _ in slots]
        slot_index = 0
        slot_end = len(slots[0].text)
        for _, start, end, new_start, new_end in matcher.get_opcodes():
            while slot_end <= start and slot_index < len(slots) - 1:
                slot_index += 1
                slot_end += len(slots[slot_index].text)
            if start == end:
                pieces[slot_index].append(replacement[new_start:new_end])
                continue
            cursor = start
            while cursor < end:
                overlap_end = min(slot_end, end)
                mapped_start = new_start + (cursor - start) * (new_end - new_start) // (end - start)
                mapped_end = new_start + (overlap_end - start) * (new_end - new_start) // (end - start)
                pieces[slot_index].append(replacement[mapped_start:mapped_end])
                cursor = overlap_end
                if cursor < end:
                    slot_index += 1
                    slot_end += len(slots[slot_index].text)
        mapped = ["".join(parts) for parts in pieces]
        if replacement.strip() and len(slots) > 1:
            ChapterHtmlSerializer._align_words(slots, mapped)
            ChapterHtmlSerializer._keep_link_text(slots, mapped)
        for slot, value in zip(slots, mapped, strict=True):
            setattr(slot.element, slot.attribute, value)

    @staticmethod
    def _align_words(slots: list[TextSlot], mapped: list[str]) -> None:
        """Avoid splitting a word across a former whitespace boundary after a rewrite."""
        for i in range(1, len(slots)):
            left, right = mapped[i - 1], mapped[i]
            if not (left[-1:].isalpha() and right[:1].isalpha()):
                continue
            if slots[i - 1].text[-1:].isspace():
                start = left.rfind(" ") + 1
                if start:
                    mapped[i - 1], mapped[i] = left[:start], left[start:] + right
            elif slots[i].text[:1].isspace():
                end = right.find(" ")
                if end > 0:
                    mapped[i - 1], mapped[i] = left + right[:end], right[end:]

    @staticmethod
    def _keep_link_text(slots: list[TextSlot], mapped: list[str]) -> None:
        """Keep a clickable label when a rewrite moves all text outside a link."""
        links: dict[etree._Element, list[int]] = {}
        for index, slot in enumerate(slots):
            owner = slot.owner
            while owner is not None:
                if isinstance(owner.tag, str) and etree.QName(owner).localname.lower() == "a":
                    if owner.get("href"):
                        links.setdefault(owner, []).append(index)
                    break
                owner = owner.getparent()

        linked = {idx for indices in links.values() for idx in indices}
        for indices in links.values():
            if any(mapped[i].strip() for i in indices) or not any(slots[i].text.strip() for i in indices):
                continue
            # Transfer an adjacent word without changing the paragraph or stealing another link's label.
            left, right = indices[0], indices[-1]
            if right + 1 < len(slots) and right + 1 not in linked:
                match = re.match(r"\s*\S+", mapped[right + 1])
                if match:
                    mapped[right] += match[0]
                    mapped[right + 1] = mapped[right + 1][match.end() :]
                    continue
            if left and left - 1 not in linked:
                match = re.search(r"\S+\s*$", mapped[left - 1])
                if match:
                    mapped[left] = match[0] + mapped[left]
                    mapped[left - 1] = mapped[left - 1][: match.start()]
                    continue
            raise ValueError("Cannot preserve link text after editing")


class EpubParser:
    """Parses an EPUB archive into a Book domain object."""

    @staticmethod
    def _find_opf_path(container_xml: str | IO[bytes]) -> str | None:
        """Locate the OPF package path inside container.xml."""
        try:
            parser = etree.XMLParser(resolve_entities=False, no_network=True)
            tree = etree.parse(container_xml, parser)
        except (etree.XMLSyntaxError, OSError):
            logger.debug("Failed to parse container.xml: %s", container_xml)
            return None
        root = tree.getroot()
        if root is None:
            return None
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
    def _parse_opf(opf_path: str | IO[bytes]) -> tuple[dict[str, str], list[str], tuple[str, str, str]]:
        """Parse the OPF manifest and spine."""
        try:
            parser = etree.XMLParser(resolve_entities=False, no_network=True)
            tree = etree.parse(opf_path, parser)
        except (etree.XMLSyntaxError, OSError):
            logger.debug("Failed to parse OPF: %s", opf_path)
            return {}, [], ("", "", "")
        root = tree.getroot()
        if root is None:
            return {}, [], ("", "", "")
        ns = {"opf": "http://www.idpf.org/2007/opf"}

        manifest = root.find("opf:manifest", ns)
        if manifest is None:
            manifest = root.find("manifest")

        manifest_map: dict[str, str] = {}
        nav_href = ""
        if manifest is not None:
            items = manifest.findall("opf:item", ns)
            if not items:
                items = manifest.findall("item")
            for item in items:
                item_id = item.get("id")
                href = item.get("href")
                if href and "nav" in item.get("properties", "").split():
                    nav_href = nav_href or href
                elif item_id and href:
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
        ncx_href = manifest_map.get(spine.get("toc", ""), "") if spine is not None else ""
        return manifest_map, spine_refs, (nav_href, ncx_href, root.findtext(f".//{{{_DC_NS}}}language") or "")

    @staticmethod
    def _archive_path(href: str, directory: str = "") -> str | None:
        try:
            url = urlsplit(href)
        except ValueError:
            return None
        if url.scheme or url.netloc or not url.path:
            return None
        path = posixpath.normpath(posixpath.join(directory, unquote(url.path)))
        if path.startswith(("/", "../")) or path in {".", ".."} or "\\" in path:
            return None
        return path

    @classmethod
    def find_opf_archive_path(cls, archive: zipfile.ZipFile) -> str | None:
        """Locate the OPF package entry inside an open EPUB archive."""
        entries = {item.filename for item in archive.infolist() if not item.is_dir()}
        if "META-INF/container.xml" not in entries:
            return None
        with archive.open("META-INF/container.xml") as container:
            rootfile = cls._find_opf_path(container)
        opf_path = rootfile if rootfile is not None and rootfile in entries else cls._archive_path(rootfile or "")
        return opf_path if opf_path is not None and opf_path in entries else None

    def _navigation_titles(self, archive: zipfile.ZipFile, path: str) -> dict[str, str]:
        try:
            parser = etree.XMLParser(resolve_entities=False, no_network=True)
            with archive.open(path) as member:
                root = etree.parse(member, parser)
        except (KeyError, etree.XMLSyntaxError):
            return {}
        titles: dict[str, str] = {}
        directory = posixpath.dirname(path)
        nav_type = "{http://www.idpf.org/2007/ops}type"
        for nav in root.iter("{*}nav"):
            if "toc" not in nav.get(nav_type, "").split():
                continue
            for link in nav.iter("{*}a"):
                target = self._archive_path(link.get("href", ""), directory)
                title = " ".join("".join(text for text in link.itertext() if isinstance(text, str)).split())
                if target and title:
                    titles.setdefault(target, title)
        for point in root.iter("{*}navPoint"):
            content = point.find("{*}content")
            label = point.find("{*}navLabel/{*}text")
            if content is not None and label is not None:
                target = self._archive_path(content.get("src", ""), directory)
                title = " ".join("".join(text for text in label.itertext() if isinstance(text, str)).split())
                if target and title:
                    titles.setdefault(target, title)
        return titles

    def _chapter_paths(self, archive: zipfile.ZipFile) -> tuple[list[str], dict[str, str], str]:
        names = [item.filename for item in archive.infolist() if not item.is_dir()]
        entries = set(names)
        if len(entries) != len(names):
            raise ValueError("EPUB contains duplicate archive entries")
        candidates = {name for name in entries if name.lower().endswith((".html", ".htm", ".xhtml"))}
        opf_path = self.find_opf_archive_path(archive)
        titles: dict[str, str] = {}
        language = ""
        if opf_path is not None:
            with archive.open(opf_path) as opf:
                manifest, spine, (nav, ncx, language) = self._parse_opf(opf)
            directory = posixpath.dirname(opf_path)
            for href in (ncx, nav):
                nav_path = self._archive_path(href, directory)
                if nav_path is not None:
                    titles.update(self._navigation_titles(archive, nav_path))
                    candidates.discard(nav_path)
            if spine:
                ordered = (self._archive_path(manifest.get(ref, ""), directory) for ref in spine)
                resolved = list(dict.fromkeys(path for path in ordered if path is not None and path in candidates))
                if resolved:
                    return resolved, titles, language

        logger.debug("No usable spine found, sorting HTML documents by filename")
        return sorted(candidates, key=lambda path: (natural_sort_key(posixpath.basename(path)), path)), titles, language

    def parse(self, epub_file: str, *, protect_inline: bool = False) -> Book:
        """Read chapter documents from an EPUB archive in reading order."""
        book = Book()
        book.source_epub = epub_file
        with zipfile.ZipFile(epub_file) as archive:
            paths, titles, language = self._chapter_paths(archive)
            for path in paths:
                chapter = ChapterExtractor.from_bytes(archive.read(path), path, path, protect_inline=protect_inline)
                chapter.title = titles.get(path, "")
                chapter.source_language = chapter.source_language or language
                book.chapters.append(chapter)
        logger.debug("Parsed %s with %d chapter(s)", epub_file, len(book.chapters))
        return book
