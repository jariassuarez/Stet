"""Paragraph-boundary chapter chunking for long EPUB chapters."""

from stet.utils import estimate_tokens

DEFAULT_MAX_CHUNK_TOKENS = 3000


def chunk_paragraphs(paragraphs: list[str], *, max_tokens: int = DEFAULT_MAX_CHUNK_TOKENS) -> list[list[str]]:
    """Split paragraphs into token-bounded chunks without splitting individual paragraphs."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    if not paragraphs:
        return []

    chunks: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0

    for paragraph in paragraphs:
        para_tokens = estimate_tokens(paragraph)
        if current and current_tokens + para_tokens > max_tokens:
            chunks.append(current)
            current = [paragraph]
            current_tokens = para_tokens
        else:
            current.append(paragraph)
            current_tokens += para_tokens

    if current:
        chunks.append(current)
    return chunks
