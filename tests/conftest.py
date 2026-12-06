import os
import zipfile

import pytest

from stet.domain import Book, Chapter


@pytest.fixture
def sample_chapter() -> Chapter:
    return Chapter(
        paragraphs=["First paragraph.", "Second paragraph.", "Third paragraph."],
        source_path="chapter1.xhtml",
    )


@pytest.fixture
def sample_book(sample_chapter: Chapter) -> Book:
    book = Book()
    book.source_epub = "test.epub"
    book.chapters.append(sample_chapter)
    book.chapters.append(
        Chapter(
            paragraphs=["Another chapter.", "With more text."],
            source_path="chapter2.xhtml",
        )
    )
    return book


@pytest.fixture
def minimal_epub_path(tmp_path: pytest.TempPathFactory) -> str:
    """Create a minimal valid EPUB for testing."""
    path = str(tmp_path / "minimal.epub")
    mimetype = b"application/epub+zip"

    container_xml = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""

    content_opf = """<?xml version="1.0" encoding="UTF-8"?>
<package version="3.0" xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Test Book</dc:title>
    <dc:identifier id="uid">test-book-001</dc:identifier>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="chapter1" href="chapter1.xhtml" media-type="application/xhtml+xml"/>
    <item id="chapter2" href="chapter2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="chapter1"/>
    <itemref idref="chapter2"/>
  </spine>
</package>
"""

    chapter1_xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml">
<head>
  <meta charset="utf-8"/>
  <title>Chapter 1</title>
</head>
<body>
  <h1>Chapter 1: The Beginning</h1>
  <p>It was a dark and stormy night.</p>
  <p>The wind howled through the trees.</p>
  <p>A strange figure appeared at the door.</p>
</body>
</html>
"""

    chapter2_xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml">
<head>
  <meta charset="utf-8"/>
  <title>Chapter 2</title>
</head>
<body>
  <h1>Chapter 2: The Discovery</h1>
  <p>The morning sun revealed the truth.</p>
  <p>Nothing would ever be the same again.</p>
  <p><script>alert('xss')</script></p>
  <p>    </p>
  <p>Hidden <span>treasure</span> was found.</p>
</body>
</html>
"""

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", mimetype, compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", content_opf)
        zf.writestr("OEBPS/chapter1.xhtml", chapter1_xhtml)
        zf.writestr("OEBPS/chapter2.xhtml", chapter2_xhtml)

    return path


@pytest.fixture
def epub_without_spine(tmp_path: pytest.TempPathFactory) -> str:
    """Create an EPUB without a proper spine for testing fallback behavior."""
    path = str(tmp_path / "no_spine.epub")
    mimetype = b"application/epub+zip"

    container_xml = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""

    content_opf = """<?xml version="1.0" encoding="UTF-8"?>
<package version="3.0" xmlns="http://www.idpf.org/2007/opf">
  <metadata>
    <dc:title xmlns:dc="http://purl.org/dc/elements/1.1/">No Spine</dc:title>
  </metadata>
  <manifest>
    <item id="page" href="page.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
</package>
"""

    page_xhtml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><meta charset="utf-8"/></head>
<body><p>Standalone page.</p></body>
</html>
"""

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", mimetype, compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", content_opf)
        zf.writestr("OEBPS/page.xhtml", page_xhtml)

    return path


@pytest.fixture
def fixtures_dir() -> str:
    return os.path.join(os.path.dirname(__file__), "fixtures")
