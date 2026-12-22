"""General utility functions."""

import os
import re
import tempfile
from collections.abc import Collection, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def is_xml_text(text: str) -> bool:
    """Return whether text contains only XML 1.0 characters."""
    return _INVALID_XML.search(text) is None


def stet_version() -> str:
    """Return the installed Stet package version, or 'dev' for an uninstalled checkout."""
    try:
        return version("stet")
    except PackageNotFoundError:
        return "dev"


def natural_sort_key(s: str) -> list[int | str]:
    """Generate a sort key for natural (human-friendly) string sorting."""
    return [int(text) if text.isdecimal() else text.lower() for text in re.split(r"(\d+)", s)]


def discover_epubs(directory: Path) -> list[Path]:
    """Return naturally sorted .epub files inside *directory* (empty if not a directory)."""
    if not directory.is_dir():
        return []
    try:
        entries = list(directory.iterdir())
    except OSError:
        return []
    return sorted(
        (path for path in entries if path.is_file() and path.suffix.lower() == ".epub"),
        key=lambda path: (natural_sort_key(path.name), path.name),
    )


def validate_chapter_range(count: int, initial: int, final: int) -> range:
    """Return the validated, zero-based range of chapters to process."""
    if not 0 <= initial <= count:
        raise ValueError("Initial chapter out of range")
    if not 0 <= final <= count:
        raise ValueError("Final chapter out of range")
    stop = final or count
    if stop < initial:
        raise ValueError("Final must be >= initial")
    return range(initial, stop)


def select_chapters(count: int, initial: int, final: int, excluded: Collection[int] = ()) -> Sequence[int]:
    """Return chapter indices in reading order after validating exclusions."""
    chapter_range = validate_chapter_range(count, initial, final)
    if not excluded:
        return chapter_range
    if any(not 0 <= index < count for index in excluded):
        raise ValueError(f"Excluded chapter index must be between 0 and {count - 1}")
    selected = [index for index in chapter_range if index not in excluded]
    if chapter_range and not selected:
        raise ValueError("All chapters in the selected range are excluded")
    return selected


def atomic_write_text(path: Path, content: str, *, prefix: str = ".stet-", owner_only: bool = False) -> Path:
    """Atomically write UTF-8 text to *path*, optionally with owner-only POSIX permissions.

    Only directories created by this call receive owner-only permissions; existing
    parent directories are never chmodded.
    """
    created_dirs: list[Path] = []
    ancestor = path.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        created_dirs.append(ancestor)
        ancestor = ancestor.parent
    path.parent.mkdir(parents=True, exist_ok=True)
    if owner_only and os.name == "posix":
        for directory in created_dirs:
            os.chmod(directory, 0o700)

    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    fd_owned = False
    try:
        if owner_only and os.name == "posix":
            os.chmod(fd, 0o600)
        fd_owned = True
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        if not fd_owned:
            os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise
    return path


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
