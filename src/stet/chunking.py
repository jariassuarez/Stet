"""Paragraph-boundary chapter chunking for long EPUB chapters."""

from stet.utils import estimate_tokens

DEFAULT_MAX_CHUNK_TOKENS = 3000
DEFAULT_CHUNK_OVERLAP = 2

_CONTEXT_HEADER = "[Previous context — read only, do NOT include in your output]\n"
_BODY_HEADER = "\n\n[Chapter text to edit — return one entry per paragraph below]\n"


def chunk_paragraph_ranges(
    paragraphs: list[str], *, max_tokens: int = DEFAULT_MAX_CHUNK_TOKENS
) -> list[tuple[int, int]]:
    """Return half-open (start, end) paragraph index ranges bounded by max_tokens."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    if not paragraphs:
        return []

    ranges: list[tuple[int, int]] = []
    start = 0
    current_tokens = 0

    for idx, paragraph in enumerate(paragraphs):
        para_tokens = estimate_tokens(paragraph)
        if idx > start and current_tokens + para_tokens > max_tokens:
            ranges.append((start, idx))
            start = idx
            current_tokens = para_tokens
        else:
            current_tokens += para_tokens

    ranges.append((start, len(paragraphs)))
    return ranges


def chunk_paragraphs(paragraphs: list[str], *, max_tokens: int = DEFAULT_MAX_CHUNK_TOKENS) -> list[list[str]]:
    """Split paragraphs into token-bounded chunks without splitting individual paragraphs."""
    return [paragraphs[start:end] for start, end in chunk_paragraph_ranges(paragraphs, max_tokens=max_tokens)]


def format_chunk_with_context(chunk: list[str], previous_tail: list[str]) -> str:
    """Format a chunk with optional read-only context from the end of the preceding chunk."""
    body = "\n\n".join(chunk)
    if not previous_tail:
        return body
    context = "\n\n".join(previous_tail)
    return f"{_CONTEXT_HEADER}{context}{_BODY_HEADER}{body}"


def split_chunk_context(text: str) -> tuple[list[str], list[str]]:
    """Separate an optional read-only prefix from the editable paragraphs."""
    if text.startswith(_CONTEXT_HEADER):
        context, separator, body = text.partition(_BODY_HEADER)
        if separator:
            return context.removeprefix(_CONTEXT_HEADER).split("\n\n"), body.split("\n\n")
    return [], text.split("\n\n")
