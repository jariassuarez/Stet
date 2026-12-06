from stet.domain import Book, Chapter


def test_chapter_init():
    chapter = Chapter(["p1", "p2", "p3"], "path/to/chapter.xhtml")
    assert chapter.paragraphs == ["p1", "p2", "p3"]
    assert chapter.corrected == []
    assert chapter.source_path == "path/to/chapter.xhtml"


def test_chapter_filters_empty_paragraphs():
    chapter = Chapter(["p1", "", "p2", "", "", "p3"])
    assert chapter.paragraphs == ["p1", "p2", "p3"]


def test_chapter_empty_list():
    chapter = Chapter([])
    assert chapter.paragraphs == []


def test_book_init():
    book = Book()
    assert book.chapters == []
    assert book.source_epub == ""


def test_book_add_chapters():
    book = Book()
    book.chapters.append(Chapter(["hello"]))
    book.chapters.append(Chapter(["world"]))
    assert len(book.chapters) == 2
