"""General utility functions."""

import re


def natural_sort_key(s: str) -> list[int | str]:
    """Generate a sort key for natural (human-friendly) string sorting."""
    return [int(text) if text.isdecimal() else text.lower() for text in re.split(r"(\d+)", s)]


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token for English prose)."""
    return max(1, len(text) // 4)


def batch_paragraphs(paragraphs: list[str], max_tokens: int) -> list[str]:
    """Group paragraphs into batches that fit within *max_tokens*.

    Each batch is a single string with paragraphs joined by double newlines.
    A paragraph that alone exceeds *max_tokens* is placed in its own batch.
    """
    batches: list[str] = []
    current_batch: list[str] = []
    current_tokens = 0

    for paragraph in paragraphs:
        para_tokens = estimate_tokens(paragraph)
        if current_tokens + para_tokens > max_tokens and current_batch:
            batches.append("\n\n".join(current_batch))
            current_batch = [paragraph]
            current_tokens = para_tokens
        else:
            current_batch.append(paragraph)
            current_tokens += para_tokens

    if current_batch:
        batches.append("\n\n".join(current_batch))

    return batches
