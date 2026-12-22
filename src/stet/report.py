"""Dry-run estimation and post-run audit reports."""

import json
import os
import re
import stat
import threading
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from stet.chunking import chunk_paragraph_ranges
from stet.domain import Book
from stet.epub import language_to_bcp47
from stet.llm import TokenUsage
from stet.prompts import Mode
from stet.utils import atomic_write_text, estimate_tokens, select_chapters

ChapterOutcome = Literal["accepted", "kept_original", "translation_failed", "skipped"]


class DecisionLog:
    """Append one private, text-free decision per line as workers finish attempts."""

    def __init__(self, destination: Path, book: Book, mode: Mode, language: str, *, reedit: bool = False) -> None:
        self.path = destination.with_name(destination.name + ".stet.log")
        self._book = book
        self._lock = threading.Lock()
        self._mode = mode
        self._reedit = reedit
        self._language = language_to_bcp47(language) or "unknown"

    def record(self, index: int, attempt: int, decision: str, reason: str = "") -> None:
        if self._reedit and decision in ("kept_original", "translation_failed"):
            decision = "re-edit rejected, output unchanged"
        chapter = self._book.chapters[index]
        heading = chapter.paragraphs[0] if chapter.paragraphs else ""
        number = re.search(r"\b(?:chapter|chapitre)\s+([0-9]{1,6})\b", chapter.title or heading, re.I)
        label = f"row {index:02d}" + (f" chapter {number[1]}" if number else "")
        step = f"attempt {attempt}/3 " if attempt else ""
        detail = f" — {reason}" if reason else ""
        stamp = datetime.now(UTC).isoformat(timespec="milliseconds")
        line = f"{stamp} {self._mode} {self._language} {label} {step}{decision}{detail}\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            if self.path.is_symlink():
                raise ValueError("Decision log cannot be a symbolic link")
            with os.fdopen(os.open(self.path, flags, 0o600), "a", encoding="utf-8") as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Decision log requires a separate regular file")
                handle.write(line)


@dataclass(frozen=True)
class RunEstimate:
    """Pre-run workload and token estimate for a selected chapter range."""

    book_name: str
    selected_chapters: int
    editable_chapters: int
    paragraphs: int
    chunks: int
    estimated_input_tokens: int
    min_requests: int
    requests_with_review: int


@dataclass(frozen=True)
class ChapterReport:
    """Per-chapter outcome summary recorded by BookCorrectionPipeline."""

    chapter_index: int
    source_path: str
    status: ChapterOutcome
    attempts: int
    paragraphs: int
    changed_paragraphs: int
    feedback_history: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunReport:
    """Structured summary of a completed pipeline run."""

    book_name: str
    elapsed_seconds: float
    chapters: tuple[ChapterReport, ...]
    usage: TokenUsage = TokenUsage()

    @property
    def accepted_count(self) -> int:
        return sum(1 for chapter in self.chapters if chapter.status == "accepted")

    @property
    def kept_original_count(self) -> int:
        return sum(1 for chapter in self.chapters if chapter.status == "kept_original")

    @property
    def skipped_count(self) -> int:
        return sum(1 for chapter in self.chapters if chapter.status == "skipped")

    @property
    def failed_count(self) -> int:
        return sum(1 for chapter in self.chapters if chapter.status == "translation_failed")

    def translation_warning(self) -> str:
        """List failed translations by console row so a reader can retry them."""
        rows = [str(ch.chapter_index) for ch in self.chapters if ch.status == "translation_failed"]
        if not rows:
            return ""
        return f"Translation incomplete. Untranslated rows ({len(rows)}): {', '.join(rows)}. See the decision log for reasons."

    def with_usage(self, usage: TokenUsage) -> "RunReport":
        """Return a copy of this report with recorded API token usage attached."""
        return RunReport(
            book_name=self.book_name,
            elapsed_seconds=self.elapsed_seconds,
            chapters=self.chapters,
            usage=usage,
        )


def estimate_book_run(
    book: Book,
    initial: int = 0,
    final: int = 0,
    *,
    max_chunk_tokens: int | None = None,
    opinion: bool = True,
    fidelity: bool = True,
    excluded: Collection[int] = (),
) -> RunEstimate:
    """Estimate chapters, chunks, input tokens, and minimum API requests without calling models."""
    indices = select_chapters(len(book.chapters), initial, final, excluded)
    editable_chapters = 0
    paragraphs = 0
    chunks = 0
    estimated_input_tokens = 0
    editor_and_fidelity = 1 + int(fidelity)

    for idx in indices:
        chapter = book.chapters[idx]
        if not chapter.paragraphs:
            continue
        editable_chapters += 1
        paragraphs += len(chapter.paragraphs)
        estimated_input_tokens += estimate_tokens("\n\n".join(chapter.paragraphs))
        if max_chunk_tokens is None:
            chunks += 1
        else:
            chunks += len(chunk_paragraph_ranges(chapter.paragraphs, max_tokens=max_chunk_tokens))

    min_requests = chunks * editor_and_fidelity

    book_name = Path(book.source_epub).name if book.source_epub else "(unnamed book)"
    return RunEstimate(
        book_name=book_name,
        selected_chapters=len(indices),
        editable_chapters=editable_chapters,
        paragraphs=paragraphs,
        chunks=chunks,
        estimated_input_tokens=estimated_input_tokens,
        min_requests=min_requests,
        requests_with_review=min_requests + (paragraphs if opinion else 0),
    )


def format_run_estimate(estimate: RunEstimate) -> str:
    """Format a RunEstimate as a concise human-readable summary."""
    requests = f"{estimate.min_requests:,}"
    if estimate.requests_with_review > estimate.min_requests:
        requests += f"–{estimate.requests_with_review:,}"
    return (
        f"Dry-run estimate for {estimate.book_name}: "
        f"{estimate.editable_chapters}/{estimate.selected_chapters} editable chapter(s), "
        f"{estimate.paragraphs:,} paragraph(s), {estimate.chunks:,} chunk(s), "
        f"~{estimate.estimated_input_tokens:,} estimated input tokens, "
        f"{requests} model request(s) for one successful pass without resume or retries."
    )


def _escape_markdown_inline(value: str) -> str:
    """Flatten text to one line and neutralize delimiters that break tables or code spans."""
    text = value.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("`", "&#96;")


def render_markdown_report(report: RunReport) -> str:
    """Render a RunReport as a GitHub-flavored Markdown audit document."""
    lines = [
        f"# Stet Run Report: {_escape_markdown_inline(report.book_name)}",
        "",
        f"- **Elapsed:** {report.elapsed_seconds:.1f}s",
        f"- **Chapters:** {len(report.chapters)} total "
        f"({report.accepted_count} accepted, {report.kept_original_count} kept_original, "
        f"{report.failed_count} translation_failed, {report.skipped_count} skipped)",
    ]
    if report.usage.requests or report.usage.total_tokens:
        lines.append(
            f"- **API Usage:** {report.usage.requests:,} request(s), "
            f"{report.usage.prompt_tokens:,} prompt + {report.usage.completion_tokens:,} completion "
            f"= {report.usage.total_tokens:,} total tokens"
        )
    lines.extend(
        [
            "",
            "| Chapter | Source | Status | Attempts | Changed / Total |",
            "| ---: | --- | --- | ---: | ---: |",
        ]
    )
    for ch in report.chapters:
        lines.append(
            f"| {ch.chapter_index} | `{_escape_markdown_inline(ch.source_path)}` "
            f"| {_escape_markdown_inline(ch.status)} | {ch.attempts} "
            f"| {ch.changed_paragraphs} / {ch.paragraphs} |"
        )

    flagged = [ch for ch in report.chapters if ch.feedback_history]
    if flagged:
        lines.extend(["", "## Retry Feedback", ""])
        for ch in flagged:
            lines.append(
                f"### Chapter {ch.chapter_index} "
                f"(`{_escape_markdown_inline(ch.source_path)}` — {_escape_markdown_inline(ch.status)})"
            )
            for idx, note in enumerate(ch.feedback_history, start=1):
                lines.append(f"{idx}. {_escape_markdown_inline(note)}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_json_report(report: RunReport) -> str:
    """Render a RunReport as formatted JSON."""
    payload = {
        "book_name": report.book_name,
        "elapsed_seconds": round(report.elapsed_seconds, 3),
        "summary": {
            "total": len(report.chapters),
            "accepted": report.accepted_count,
            "kept_original": report.kept_original_count,
            "skipped": report.skipped_count,
            "translation_failed": report.failed_count,
        },
        "usage": {
            "requests": report.usage.requests,
            "prompt_tokens": report.usage.prompt_tokens,
            "completion_tokens": report.usage.completion_tokens,
            "total_tokens": report.usage.total_tokens,
        },
        "chapters": [
            {
                "chapter_index": ch.chapter_index,
                "source_path": ch.source_path,
                "status": ch.status,
                "attempts": ch.attempts,
                "paragraphs": ch.paragraphs,
                "changed_paragraphs": ch.changed_paragraphs,
                "feedback_history": list(ch.feedback_history),
            }
            for ch in report.chapters
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def validate_report_path(path: Path, books: Collection[Path] = ()) -> None:
    """Reserve EPUB filenames for books, including aliases through symlinks."""
    resolved = path.resolve()
    if any(p.name.lower().endswith(".epub.stet.log") for p in (path, resolved)):
        raise ValueError("Report path must be separate from the decision log")
    if (
        path.suffix.lower() == ".epub"
        or resolved.suffix.lower() == ".epub"
        or any(resolved == book.resolve() for book in books)
    ):
        raise ValueError("Report path must be separate from EPUB files")


def write_report(report: RunReport, path: Path, *, books: Collection[Path] = ()) -> Path:
    """Atomically write a RunReport as JSON (.json) or Markdown (all other extensions)."""
    validate_report_path(path, books)
    content = render_json_report(report) if path.suffix.lower() == ".json" else render_markdown_report(report)
    return atomic_write_text(path, content, prefix=".report-")
