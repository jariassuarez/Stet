"""Incremental chapter-level checkpointing for automatic resume after interruption."""

import hashlib
import json
import threading
from pathlib import Path

from stet.utils import atomic_write_text


def checkpoint_path(output_epub: Path) -> Path:
    """Return the sidecar checkpoint path next to the destination EPUB."""
    return output_epub.with_name(f"{output_epub.name}.stet-checkpoint.json")


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, or an empty string if unreadable."""
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CheckpointStore:
    """Thread-safe atomic checkpoint persistence for chapter edits."""

    def __init__(self, path: Path, source_hash: str, chapters: dict[int, list[str]] | None = None) -> None:
        self.path = path
        self.source_hash = source_hash
        self.chapters: dict[int, list[str]] = dict(chapters) if chapters else {}
        self._lock = threading.Lock()

    @classmethod
    def load(cls, path: Path, source_hash: str) -> "CheckpointStore":
        """Load an existing checkpoint if present and matching source_hash."""
        if not path.is_file():
            return cls(path, source_hash)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls(path, source_hash)
        if not isinstance(raw, dict) or raw.get("source_sha256") != source_hash:
            return cls(path, source_hash)
        raw_chapters = raw.get("chapters")
        if not isinstance(raw_chapters, dict):
            return cls(path, source_hash)
        parsed: dict[int, list[str]] = {}
        for key, value in raw_chapters.items():
            if (
                isinstance(key, str)
                and key.isdigit()
                and isinstance(value, list)
                and all(isinstance(p, str) for p in value)
            ):
                parsed[int(key)] = list(value)
        return cls(path, source_hash, parsed)

    def record(self, index: int, corrected: list[str]) -> None:
        """Record a completed chapter and atomically persist the checkpoint."""
        with self._lock:
            self.chapters[index] = list(corrected)
            self._write_locked()

    def _write_locked(self) -> None:
        payload = json.dumps(
            {
                "source_sha256": self.source_hash,
                "chapters": {str(idx): paragraphs for idx, paragraphs in sorted(self.chapters.items())},
            },
            ensure_ascii=False,
        )
        atomic_write_text(self.path, payload, prefix=".checkpoint-")

    def clear(self) -> None:
        """Remove the checkpoint file after a completed run."""
        with self._lock:
            self.chapters.clear()
            self.path.unlink(missing_ok=True)
