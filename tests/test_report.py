import json

from stet.domain import Book, Chapter
from stet.llm import TokenUsage
from stet.report import (
    ChapterReport,
    RunReport,
    estimate_book_run,
    format_run_estimate,
    render_json_report,
    render_markdown_report,
    write_report,
)


def _sample_book() -> Book:
    book = Book()
    book.source_epub = "/tmp/sample-novel.epub"
    book.chapters = [
        Chapter(["Short paragraph one.", "Short paragraph two."], "ch0.xhtml"),
        Chapter(["word " * 80, "word " * 80, "word " * 80], "ch1.xhtml"),
        Chapter([], "empty.xhtml"),
    ]
    return book


def test_estimate_book_run_counts_chunks_tokens_and_requests():
    book = _sample_book()
    estimate = estimate_book_run(book, initial=0, final=0, max_chunk_tokens=150, opinion=True, fidelity=True)

    assert estimate.book_name == "sample-novel.epub"
    assert estimate.selected_chapters == 3
    assert estimate.editable_chapters == 2
    assert estimate.paragraphs == 5
    assert estimate.chunks == 4  # 1 chunk for ch0 + 3 chunks for ch1
    assert estimate.min_requests == 8
    assert estimate.requests_with_review == 13  # 4 chunks * (editor + fidelity) + 5 paragraph reviews
    assert estimate.estimated_input_tokens > 0

    text = format_run_estimate(estimate)
    assert "sample-novel.epub" in text
    assert "4 chunk" in text
    assert "8–13" in text


def test_estimate_book_run_respects_range_and_disabled_checks():
    book = _sample_book()
    estimate = estimate_book_run(book, initial=0, final=1, max_chunk_tokens=None, opinion=False, fidelity=False)

    assert estimate.selected_chapters == 1
    assert estimate.chunks == 1
    assert estimate.min_requests == estimate.requests_with_review == 1


def test_render_and_write_markdown_and_json_reports(tmp_path):
    report = RunReport(
        book_name="sample-novel.epub",
        elapsed_seconds=12.4,
        chapters=(
            ChapterReport(
                chapter_index=0,
                source_path="ch0.xhtml",
                status="accepted",
                attempts=1,
                paragraphs=2,
                changed_paragraphs=2,
            ),
            ChapterReport(
                chapter_index=1,
                source_path="ch1.xhtml",
                status="kept_original",
                attempts=3,
                paragraphs=3,
                changed_paragraphs=0,
                feedback_history=("Paragraph 1 dropped number 42.", "Focus on paragraph(s) 2: Omission."),
            ),
        ),
        usage=TokenUsage(prompt_tokens=1200, completion_tokens=900, total_tokens=2100, requests=5),
    )

    assert report.accepted_count == 1
    assert report.kept_original_count == 1
    assert report.skipped_count == 0

    md = render_markdown_report(report)
    assert "sample-novel.epub" in md
    assert "kept_original" in md
    assert "Paragraph 1 dropped number 42." in md
    assert "2,100" in md

    js = json.loads(render_json_report(report))
    assert js["summary"]["accepted"] == 1
    assert js["summary"]["kept_original"] == 1
    assert js["usage"]["total_tokens"] == 2100
    assert len(js["chapters"]) == 2

    md_path = write_report(report, tmp_path / "audit.md")
    json_path = write_report(report, tmp_path / "audit.json")
    assert md_path.read_text(encoding="utf-8") == md
    assert json.loads(json_path.read_text(encoding="utf-8")) == js


def test_render_markdown_report_escapes_table_cells_and_flattens_feedback():
    report = RunReport(
        book_name="sample|novel`name.epub",
        elapsed_seconds=1.0,
        chapters=(
            ChapterReport(
                chapter_index=0,
                source_path="ch|0`x.xhtml",
                status="kept_original",
                attempts=2,
                paragraphs=3,
                changed_paragraphs=1,
                feedback_history=("Paragraph 1 dropped number 42.\nSecond line here.", "Note\rmore"),
            ),
        ),
    )

    md = render_markdown_report(report)

    assert "# Stet Run Report: sample\\|novel&#96;name.epub" in md
    assert r"| 0 | `ch\|0&#96;x.xhtml` | kept_original | 2 | 1 / 3 |" in md
    assert "1. Paragraph 1 dropped number 42. Second line here." in md
    assert "2. Note more" in md


def test_report_refuses_epub_alias(tmp_path):
    import pytest

    book = tmp_path / "book.epub"
    book.write_bytes(b"sample")
    alias = tmp_path / "report.md"
    alias.symlink_to(book)
    with pytest.raises(ValueError, match="EPUB"):
        write_report(RunReport("book.epub", 0, ()), alias)
    assert alias.is_symlink()


def test_decision_log_refuses_aliases_of_the_book(tmp_path):
    import pytest

    from stet.report import DecisionLog

    source = tmp_path / "source.epub"
    source.write_bytes(b"untouched")
    log = DecisionLog(tmp_path / "out.epub", _sample_book(), "translation", "French")
    log.path.symlink_to(source)
    with pytest.raises(ValueError, match="symbolic link"):
        log.record(0, 1, "accepted")
    log.path.unlink()
    log.path.hardlink_to(source)
    with pytest.raises(ValueError, match="separate regular file"):
        log.record(0, 1, "accepted")
    assert source.read_bytes() == b"untouched"


def test_report_cannot_overwrite_decision_history(tmp_path):
    import pytest

    log = tmp_path / "book.epub.stet.log"
    log.write_text("attempt 3/3 rejected")
    with pytest.raises(ValueError, match="decision log"):
        write_report(RunReport("book.epub", 0, ()), log)
    assert log.read_text() == "attempt 3/3 rejected"
