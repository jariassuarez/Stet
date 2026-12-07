"""Dry-run estimation and post-run audit reports."""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from stet.chunking import chunk_paragraph_ranges
from stet.domain import Book
from stet.llm import TokenUsage
from stet.utils import estimate_tokens

ChapterOutcome = Literal["accepted", "kept_original", "skipped"]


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
) -> RunEstimate:
    """Estimate chapters, chunks, input tokens, and minimum API requests without calling models."""
    count = len(book.chapters)
    if not 0 <= initial <= count:
        raise ValueError("Initial chapter out of range")
    if not 0 <= final <= count:
        raise ValueError("Final chapter out of range")
    stop = final or count
    if stop < initial:
        raise ValueError("Final must be >= initial")

    editable_chapters = 0
    paragraphs = 0
    chunks = 0
    estimated_input_tokens = 0
    roles_per_chunk = 1 + int(opinion) + int(fidelity)

    for idx in range(initial, stop):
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

    book_name = Path(book.source_epub).name if book.source_epub else "(unnamed book)"
    return RunEstimate(
        book_name=book_name,
        selected_chapters=stop - initial,
        editable_chapters=editable_chapters,
        paragraphs=paragraphs,
        chunks=chunks,
        estimated_input_tokens=estimated_input_tokens,
        min_requests=chunks * roles_per_chunk,
    )


def format_run_estimate(estimate: RunEstimate) -> str:
    """Format a RunEstimate as a concise human-readable summary."""
    return (
        f"Dry-run estimate for {estimate.book_name}: "
        f"{estimate.editable_chapters}/{estimate.selected_chapters} editable chapter(s), "
        f"{estimate.paragraphs:,} paragraph(s), {estimate.chunks:,} chunk(s), "
        f"~{estimate.estimated_input_tokens:,} estimated input tokens, "
        f"at least {estimate.min_requests:,} model request(s)."
    )


def render_markdown_report(report: RunReport) -> str:
    """Render a RunReport as a GitHub-flavored Markdown audit document."""
    lines = [
        f"# Stet Run Report: {report.book_name}",
        "",
        f"- **Elapsed:** {report.elapsed_seconds:.1f}s",
        f"- **Chapters:** {len(report.chapters)} total "
        f"({report.accepted_count} accepted, {report.kept_original_count} kept_original, "
        f"{report.skipped_count} skipped)",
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
            f"| {ch.chapter_index} | `{ch.source_path}` | {ch.status} | {ch.attempts} "
            f"| {ch.changed_paragraphs} / {ch.paragraphs} |"
        )

    flagged = [ch for ch in report.chapters if ch.feedback_history]
    if flagged:
        lines.extend(["", "## Retry Feedback", ""])
        for ch in flagged:
            lines.append(f"### Chapter {ch.chapter_index} (`{ch.source_path}` — {ch.status})")
            for idx, note in enumerate(ch.feedback_history, start=1):
                lines.append(f"{idx}. {note}")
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


def write_report(report: RunReport, path: Path) -> Path:
    """Atomically write a RunReport as JSON (.json) or Markdown (all other extensions)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = render_json_report(report) if path.suffix.lower() == ".json" else render_markdown_report(report)
    fd, tmp_name = tempfile.mkstemp(prefix=".report-", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path
