import pytest
from lxml import etree

from stet.domain import Book, Chapter
from stet.epub import ChapterExtractor, ChapterHtmlSerializer, EpubParser

XHTML_NS = "http://www.w3.org/1999/xhtml"


def _stet_source_elements(rendered: bytes) -> list[etree._Element]:
    root = etree.fromstring(rendered)
    return [
        element for element in root.iter() if isinstance(element.tag, str) and element.get("class") == "stet-source"
    ]


class TestChapterExtractor:
    def test_extracts_paragraphs(self, tmp_path):
        html_file = tmp_path / "test.html"
        html_file.write_text(
            """<!DOCTYPE html>
<html>
<body>
<p>First paragraph.</p>
<p>Second paragraph.</p>
</body>
</html>""",
            encoding="utf-8",
        )

        chapter = ChapterExtractor.from_html(str(html_file), "test.html")
        assert chapter.paragraphs == ["First paragraph.", "Second paragraph."]
        assert chapter.source_path == "test.html"

    def test_removes_scripts_and_styles(self, tmp_path):
        html_file = tmp_path / "test.html"
        html_file.write_text(
            """<!DOCTYPE html>
<html>
<body>
<p>Valid paragraph.</p>
<script>alert('bad')</script>
<style>.red{color:red}</style>
<noscript>No script</noscript>
<p>Another valid.</p>
</body>
</html>""",
            encoding="utf-8",
        )

        chapter = ChapterExtractor.from_html(str(html_file))
        assert "alert" not in " ".join(chapter.paragraphs)
        assert ".red" not in " ".join(chapter.paragraphs)
        assert chapter.paragraphs == ["Valid paragraph.", "Another valid."]

    def test_replaces_br_with_newline(self, tmp_path):
        html_file = tmp_path / "test.html"
        html_file.write_text(
            """<!DOCTYPE html>
<html>
<body>
<p>Line one<br/>Line two</p>
</body>
</html>""",
            encoding="utf-8",
        )

        chapter = ChapterExtractor.from_html(str(html_file))
        # <br/> is replaced with \n, then text is split on newlines
        assert "Line one" in chapter.paragraphs
        assert "Line two" in chapter.paragraphs

    def test_appends_newline_to_block_tags(self, tmp_path):
        html_file = tmp_path / "test.html"
        html_file.write_text(
            """<!DOCTYPE html>
<html>
<body>
<div>Block one</div>
<div>Block two</div>
</body>
</html>""",
            encoding="utf-8",
        )

        chapter = ChapterExtractor.from_html(str(html_file))
        assert "Block one" in chapter.paragraphs
        assert "Block two" in chapter.paragraphs

    def test_empty_html(self, tmp_path):
        html_file = tmp_path / "test.html"
        html_file.write_text(
            """<!DOCTYPE html>
<html><body></body></html>""",
            encoding="utf-8",
        )

        chapter = ChapterExtractor.from_html(str(html_file))
        assert chapter.paragraphs == []

    def test_no_body_tag(self, tmp_path):
        html_file = tmp_path / "test.html"
        html_file.write_text(
            """<!DOCTYPE html>
<html>
<p>Standalone paragraph.</p>
</html>""",
            encoding="utf-8",
        )

        chapter = ChapterExtractor.from_html(str(html_file))
        assert chapter.paragraphs == ["Standalone paragraph."]


class TestChapterHtmlSerializer:
    def test_serialize_corrected(self):
        chapter = Chapter(["p1", "p2"], "ch.xhtml")
        chapter.corrected = ["c1", "c2"]
        html = ChapterHtmlSerializer.serialize(chapter)
        assert "<p>c1</p>" in html
        assert "<p>c2</p>" in html
        assert "p1" not in html

    def test_serialize_fallback_to_original(self):
        chapter = Chapter(["p1", "p2"], "ch.xhtml")
        html = ChapterHtmlSerializer.serialize(chapter)
        assert "<p>p1</p>" in html
        assert "<p>p2</p>" in html

    def test_escapes_html_entities(self):
        chapter = Chapter(["5 < 10 & 10 > 5"])
        html = ChapterHtmlSerializer.serialize(chapter)
        assert "5 &lt; 10 &amp; 10 &gt; 5" in html

    def test_output_structure(self):
        chapter = Chapter(["hello"])
        html = ChapterHtmlSerializer.serialize(chapter)
        assert html.startswith("<!DOCTYPE html>")
        assert '<html xmlns="http://www.w3.org/1999/xhtml">' in html
        assert '<meta charset="utf-8"/>' in html
        assert "<body>" in html
        assert "</html>" in html


class TestEpubParser:
    def test_parse_minimal_epub(self, minimal_epub_path):
        parser = EpubParser()
        book = parser.parse(minimal_epub_path)

        assert isinstance(book, Book)
        assert book.source_epub == minimal_epub_path
        assert len(book.chapters) == 2

    def test_chapter_content(self, minimal_epub_path):
        parser = EpubParser()
        book = parser.parse(minimal_epub_path)

        ch1 = book.chapters[0]
        assert ch1.source_path == "OEBPS/chapter1.xhtml"
        assert "It was a dark and stormy night." in ch1.paragraphs
        assert "The wind howled through the trees." in ch1.paragraphs

        ch2 = book.chapters[1]
        assert ch2.source_path == "OEBPS/chapter2.xhtml"
        assert "The morning sun revealed the truth." in ch2.paragraphs
        assert "Hidden treasure was found." in ch2.paragraphs
        # script content should be stripped
        assert not any("alert" in p for p in ch2.paragraphs)
        # empty paragraphs should be filtered
        assert not any(p.strip() == "" for p in ch2.paragraphs)

    def test_fallback_without_spine(self, epub_without_spine):
        parser = EpubParser()
        book = parser.parse(epub_without_spine)
        assert len(book.chapters) == 1
        assert book.chapters[0].paragraphs == ["Standalone page."]

    def test_parse_nonexistent_file(self):
        parser = EpubParser()
        with pytest.raises(FileNotFoundError):
            parser.parse("/nonexistent/file.epub")

    def test_find_opf_path_invalid_xml(self, tmp_path):
        parser = EpubParser()
        bad_xml = tmp_path / "bad.xml"
        bad_xml.write_text("not xml")
        assert parser._find_opf_path(str(bad_xml)) is None

    def test_find_opf_path_no_rootfile(self, tmp_path):
        parser = EpubParser()
        xml = tmp_path / "container.xml"
        xml.write_text('<?xml version="1.0"?><container></container>')
        assert parser._find_opf_path(str(xml)) is None

    def test_parse_opf_invalid_xml(self, tmp_path):
        parser = EpubParser()
        bad_opf = tmp_path / "bad.opf"
        bad_opf.write_text("not xml")
        manifest, spine, _ = parser._parse_opf(str(bad_opf))
        assert manifest == {}
        assert spine == []

    def test_parse_opf_no_manifest_or_spine(self, tmp_path):
        parser = EpubParser()
        opf = tmp_path / "content.opf"
        opf.write_text('<?xml version="1.0"?><package></package>')
        manifest, spine, _ = parser._parse_opf(str(opf))
        assert manifest == {}
        assert spine == []


def test_spine_resolves_escaped_paths_and_skips_duplicate_and_navigation_entries(tmp_path):
    import zipfile

    book = tmp_path / "escaped.epub"
    with zipfile.ZipFile(book, "w") as archive:
        archive.writestr("META-INF/container.xml", '<container><rootfile full-path="package/book.opf"/></container>')
        archive.writestr(
            "package/book.opf",
            """<package>
            <manifest>
              <item id="nav" href="toc.xhtml" properties="nav"/>
              <item id="one" href="../text/Part%20%231.xhtml#top"/>
              <item id="external" href="https://example.test/other.xhtml"/>
              <item id="two" href="../text/Part%202.xhtml"/>
            </manifest>
            <spine>
              <itemref idref="two"/><itemref idref="nav"/><itemref idref="external"/>
              <itemref idref="one"/><itemref idref="two"/>
            </spine>
            </package>""",
        )
        for name in ("package/toc.xhtml", "text/Part #1.xhtml", "text/Part 2.xhtml"):
            archive.writestr(name, "<html><body><p>Text</p></body></html>")

    chapters = EpubParser().parse(str(book)).chapters
    assert [chapter.source_path for chapter in chapters] == ["text/Part 2.xhtml", "text/Part #1.xhtml"]


def test_empty_legacy_html_is_an_empty_chapter():
    chapter = ChapterExtractor.from_bytes(b"", "empty.html", "empty.html")
    assert chapter.paragraphs == []


def test_bilingual_serializer_keeps_source_paragraph_after_edited_paragraph():
    raw = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        b"<p>Original first.</p><p>Unchanged second.</p>"
        b"</body></html>"
    )
    chapter = ChapterExtractor.from_bytes(raw, "ch.xhtml", "ch.xhtml")
    chapter.corrected = ["Edited first.", "Unchanged second."]

    rendered = ChapterHtmlSerializer.update(raw, chapter, bilingual=True).decode("utf-8")
    assert "Edited first." in rendered
    assert 'class="stet-source"' in rendered
    assert "Original first." in rendered
    assert rendered.index("Edited first.") < rendered.index("Original first.")
    # Unchanged paragraph should not be duplicated as a source block
    assert rendered.count("Unchanged second.") == 1


def test_language_to_bcp47_and_update_opf_language():
    from stet.epub import language_to_bcp47, update_opf_language

    assert language_to_bcp47("Spanish") == "es"
    assert language_to_bcp47("English") == "en"
    assert language_to_bcp47("ja") == "ja"
    assert language_to_bcp47("Klingon-Custom-99") is None

    opf = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        b'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        b"<dc:title>Book</dc:title>"
        b"<dc:language>ja</dc:language>"
        b"</metadata><manifest/><spine/></package>"
    )
    updated = update_opf_language(opf, "es").decode("utf-8")
    assert ">es<" in updated
    assert ">ja<" not in updated


def test_bilingual_preserves_order_for_br_separated_and_bare_body_paragraphs():
    raw = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head>'
        b"<body><div>First line.<br/>Second line.</div></body></html>"
    )
    chapter = ChapterExtractor.from_bytes(raw, "ch.xhtml", "ch.xhtml")
    chapter.corrected = ["Edited first.", "Edited second."]
    rendered = ChapterHtmlSerializer.update(raw, chapter, bilingual=True).decode("utf-8")
    assert rendered.index("First line.") < rendered.index("Second line.")

    bare_raw = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head>'
        b"<body>Bare original.</body></html>"
    )
    bare_ch = ChapterExtractor.from_bytes(bare_raw, "bare.xhtml", "bare.xhtml")
    bare_ch.corrected = ["Bare edited."]
    bare_rendered = ChapterHtmlSerializer.update(bare_raw, bare_ch, bilingual=True).decode("utf-8")
    assert 'class="stet-source"' in bare_rendered
    assert "Bare original." in bare_rendered


def test_parser_falls_back_to_filename_sort_when_spine_matches_no_html(tmp_path):
    import zipfile

    epub = tmp_path / "broken_spine.epub"
    with zipfile.ZipFile(epub, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
            "</container>",
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            '<manifest><item id="nav" href="nav.xhtml" properties="nav"/></manifest>'
            '<spine><itemref idref="missing-id"/></spine></package>',
        )
        zf.writestr(
            "OEBPS/ch1.xhtml",
            '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body><p>Hello.</p></body></html>',
        )
    book = EpubParser().parse(str(epub))
    assert len(book.chapters) == 1
    assert book.chapters[0].paragraphs == ["Hello."]


def test_language_to_bcp47_supports_region_and_script_subtags():
    from stet.epub import language_to_bcp47

    assert language_to_bcp47("pt-BR") == "pt-BR"
    assert language_to_bcp47("zh-Hans") == "zh-Hans"
    assert language_to_bcp47("Simplified Chinese") == "zh-Hans"
    assert language_to_bcp47("en_gb") == "en-GB"
    assert language_to_bcp47("not a valid tag!") is None


def test_bilingual_bare_body_text_inserts_source_in_place():
    raw = b'<html xmlns="http://www.w3.org/1999/xhtml"><body>Intro line<p>Second para</p></body></html>'
    chapter = ChapterExtractor.from_bytes(raw, "ch.xhtml", "ch.xhtml")
    chapter.corrected = ["Edited intro", "Second para"]
    updated = ChapterHtmlSerializer.update(raw, chapter, bilingual=True).decode("utf-8")
    assert updated.index("stet-source") < updated.index("Second para")


def test_bilingual_source_walks_up_from_comment_instead_of_nesting_in_paragraph():
    raw = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<xhtml:html xmlns:xhtml="http://www.w3.org/1999/xhtml"><xhtml:body>'
        b"<xhtml:p>First<br/><!-- note -->Second</xhtml:p>"
        b"</xhtml:body></xhtml:html>"
    )
    chapter = ChapterExtractor.from_bytes(raw, "ch.xhtml", "ch.xhtml")
    assert chapter.paragraphs == ["First", "Second"]
    chapter.corrected = ["Edited first.", "Edited second."]

    rendered = ChapterHtmlSerializer.update(raw, chapter, bilingual=True)
    sources = _stet_source_elements(rendered)
    assert len(sources) == 2
    assert [source.tag for source in sources] == [f"{{{XHTML_NS}}}p", f"{{{XHTML_NS}}}p"]
    assert [source.getparent().tag for source in sources] == [f"{{{XHTML_NS}}}body", f"{{{XHTML_NS}}}body"]
    assert b"<!-- note -->" in rendered


def test_bilingual_source_walks_up_from_entity_instead_of_nesting_in_paragraph():
    raw = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<!DOCTYPE html [<!ENTITY nbsp "&#160;"><!ENTITY mdash "&#8212;">]>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        b"<p>&nbsp;First<br/>&mdash;Second</p>"
        b"</body></html>"
    )
    chapter = ChapterExtractor.from_bytes(raw, "ch.xhtml", "ch.xhtml")
    assert chapter.paragraphs == ["First", "Second"]
    chapter.corrected = ["Edited first.", "Edited second."]

    rendered = ChapterHtmlSerializer.update(raw, chapter, bilingual=True)
    sources = _stet_source_elements(rendered)
    assert len(sources) == 2
    assert [source.tag for source in sources] == [f"{{{XHTML_NS}}}p", f"{{{XHTML_NS}}}p"]
    assert [source.getparent().tag for source in sources] == [f"{{{XHTML_NS}}}body", f"{{{XHTML_NS}}}body"]


def test_bilingual_source_is_inserted_inside_list_and_description_items():
    raw = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        b"<ul><li>Item one</li><li>Item two<br/>continued</li></ul>"
        b"<ol><li>Ordered item</li></ol>"
        b"<dl><dt>Term</dt><dd>Definition</dd></dl>"
        b"</body></html>"
    )
    chapter = ChapterExtractor.from_bytes(raw, "ch.xhtml", "ch.xhtml")
    assert chapter.paragraphs == ["Item one", "Item two", "continued", "Ordered item", "Term", "Definition"]
    chapter.corrected = [
        "Edited item one.",
        "Edited item two.",
        "Edited continued.",
        "Edited ordered item.",
        "Edited term.",
        "Edited definition.",
    ]

    rendered = ChapterHtmlSerializer.update(raw, chapter, bilingual=True)
    sources = _stet_source_elements(rendered)
    assert [source.tag for source in sources] == [f"{{{XHTML_NS}}}p"] * 6
    assert [source.getparent().tag for source in sources] == [
        f"{{{XHTML_NS}}}li",
        f"{{{XHTML_NS}}}li",
        f"{{{XHTML_NS}}}li",
        f"{{{XHTML_NS}}}li",
        f"{{{XHTML_NS}}}dt",
        f"{{{XHTML_NS}}}dd",
    ]


def test_bilingual_source_is_inserted_inside_table_cells():
    raw = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        b"<table><tr><td>Cell one</td><td>Cell two</td></tr></table>"
        b"</body></html>"
    )
    chapter = ChapterExtractor.from_bytes(raw, "ch.xhtml", "ch.xhtml")
    assert chapter.paragraphs == ["Cell one", "Cell two"]
    chapter.corrected = ["Edited cell one.", "Edited cell two."]

    rendered = ChapterHtmlSerializer.update(raw, chapter, bilingual=True)
    sources = _stet_source_elements(rendered)
    assert [source.tag for source in sources] == [f"{{{XHTML_NS}}}p", f"{{{XHTML_NS}}}p"]
    assert [source.getparent().tag for source in sources] == [f"{{{XHTML_NS}}}td", f"{{{XHTML_NS}}}td"]


def test_bilingual_source_is_inserted_before_block_tail_text():
    raw = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        b"<p>First paragraph.</p>Loose tail text"
        b"</body></html>"
    )
    chapter = ChapterExtractor.from_bytes(raw, "ch.xhtml", "ch.xhtml")
    assert chapter.paragraphs == ["First paragraph.", "Loose tail text"]
    chapter.corrected = ["Edited first paragraph.", "Loose tail text"]

    rendered = ChapterHtmlSerializer.update(raw, chapter, bilingual=True)
    sources = _stet_source_elements(rendered)
    assert len(sources) == 1
    source = sources[0]
    assert source.tag == f"{{{XHTML_NS}}}p"
    assert source.getparent().tag == f"{{{XHTML_NS}}}body"
    assert source.tail == "Loose tail text"
    assert rendered.index(b'class="stet-source"') < rendered.index(b"Loose tail text")


def test_bilingual_source_is_inserted_after_top_level_inline_run_before_block_siblings():
    raw = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        b"Hello <span><i>world</i></span><p>Next paragraph.</p>"
        b"</body></html>"
    )
    chapter = ChapterExtractor.from_bytes(raw, "ch.xhtml", "ch.xhtml")
    assert chapter.paragraphs == ["Hello world", "Next paragraph."]
    chapter.corrected = ["Edited hello world.", "Next paragraph."]

    rendered = ChapterHtmlSerializer.update(raw, chapter, bilingual=True)
    sources = _stet_source_elements(rendered)
    assert len(sources) == 1
    source = sources[0]
    assert source.tag == f"{{{XHTML_NS}}}p"
    assert source.getparent().tag == f"{{{XHTML_NS}}}body"
    assert source.getnext() is not None
    assert source.getnext().tag == f"{{{XHTML_NS}}}p"
    assert source.getnext().text == "Next paragraph."
    assert rendered.index(b"world.") < rendered.index(b'class="stet-source"') < rendered.index(b"Next paragraph.")


def test_bilingual_sources_sharing_top_level_inline_anchor_keep_paragraph_order():
    raw = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        b"Hello <span>world<br/></span> loose tail"
        b"</body></html>"
    )
    chapter = ChapterExtractor.from_bytes(raw, "ch.xhtml", "ch.xhtml")
    assert chapter.paragraphs == ["Hello world", "loose tail"]
    chapter.corrected = ["Edited hello world", "Edited loose tail"]

    rendered = ChapterHtmlSerializer.update(raw, chapter, bilingual=True)
    sources = _stet_source_elements(rendered)
    assert len(sources) == 2
    hello_source, tail_source = sources
    assert hello_source.text == "Hello world"
    assert tail_source.text == "loose tail"
    assert hello_source.getparent().tag == f"{{{XHTML_NS}}}body"
    assert tail_source.getparent().tag == f"{{{XHTML_NS}}}body"
    assert hello_source.getnext() is tail_source
    assert hello_source.tail == " Edited loose tail"
    assert tail_source.tail is None
    hello_markup = b'<p class="stet-source">Hello world</p>'
    tail_markup = b'<p class="stet-source">loose tail</p>'
    assert rendered.index(b"Edited hello") < rendered.index(hello_markup)
    assert rendered.index(hello_markup) < rendered.index(b"Edited loose tail")
    assert rendered.index(b"Edited loose tail") < rendered.index(tail_markup)


@pytest.mark.parametrize("nav_format", ["epub3", "epub2"])
def test_chapter_titles_follow_navigation_targets(tmp_path, nav_format):
    import zipfile

    path = tmp_path / "titles.epub"
    nav_item = (
        '<item id="nav" href="Text/toc.xhtml" properties="nav"/>'
        if nav_format == "epub3"
        else '<item id="nav" href="Text/toc.ncx" media-type="application/x-dtbncx+xml"/>'
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("META-INF/container.xml", '<container><rootfile full-path="package.opf"/></container>')
        archive.writestr(
            "package.opf",
            f'<package><manifest>{nav_item}<item id="one" href="Text/part%2001.xhtml"/>'
            '<item id="two" href="Text/part02.xhtml"/></manifest>'
            '<spine toc="nav"><itemref idref="two"/><itemref idref="one"/></spine></package>',
        )
        archive.writestr("Text/part 01.xhtml", "<html><body><p>First.</p></body></html>")
        archive.writestr("Text/part02.xhtml", "<html><body><p>Second.</p></body></html>")
        if nav_format == "epub3":
            archive.writestr(
                "Text/toc.xhtml",
                '<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="landmarks">'
                '<a href="part%2001.xhtml">Body</a></nav><nav epub:type="toc">'
                '<a href="part%2001.xhtml#heading">The <em>Beginning</em></a></nav></body></html>',
            )
        else:
            archive.writestr(
                "Text/toc.ncx",
                "<ncx><navMap><navPoint><navLabel><text>The Beginning</text></navLabel>"
                '<content src="part%2001.xhtml#heading"/></navPoint></navMap></ncx>',
            )
    book = EpubParser().parse(str(path))
    assert [(chapter.source_path, chapter.title) for chapter in book.chapters] == [
        ("Text/part02.xhtml", ""),
        ("Text/part 01.xhtml", "The Beginning"),
    ]
