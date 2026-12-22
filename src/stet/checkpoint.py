"""Incremental chapter-level checkpointing for automatic resume after interruption."""

import hashlib
import json
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter, ValidationError

from stet.models import FidelityCheck, ReviewVerdict
from stet.utils import atomic_write_text, is_xml_text, stet_version


def checkpoint_path(output_epub: Path) -> Path:
    """Return the sidecar checkpoint path next to the destination EPUB."""
    return output_epub.with_name(f"{output_epub.name}.stet-checkpoint.json")


def settings_fingerprint(**settings: object) -> str:
    """Hash effective editing settings without persisting their contents."""
    data = json.dumps([stet_version(), settings], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ReviewDraft:
    """A candidate and its diagnostics, pending a human decision."""

    outcome: Literal["accepted", "kept_original", "skipped"]
    attempts: int
    feedback_history: tuple[str, ...] = ()
    candidate: tuple[str, ...] = ()
    guard_note: str | None = None
    review_verdict: ReviewVerdict | None = None
    fidelity_check: FidelityCheck | None = None
    proposed_names: dict[str, str] | None = None


_REVIEW_DRAFT = TypeAdapter(ReviewDraft)


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, or an empty string if unreadable."""
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()


class CheckpointStore:
    """Thread-safe atomic checkpoint persistence for chapter edits."""

    def __init__(
        self, path: Path, source_hash: str, chapters: dict[int, list[str]] | None = None, *, settings_hash: str = ""
    ) -> None:
        self.path = path
        self.source_hash = source_hash
        self.settings_hash = settings_hash
        self.chapters: dict[int, list[str]] = dict(chapters) if chapters else {}
        self.reviews: dict[int, ReviewDraft] = {}
        self.decisions: dict[int, list[str]] = {}
        self._lock = threading.Lock()

    @classmethod
    def load(cls, path: Path, source_hash: str, *, settings_hash: str = "") -> "CheckpointStore":
        """Load an existing checkpoint if present and matching source_hash."""
        store = cls(path, source_hash, settings_hash=settings_hash)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return store
        if (
            not isinstance(raw, dict)
            or not source_hash
            or raw.get("source_sha256") != source_hash
            or raw.get("settings_sha256", "") != settings_hash
        ):
            return store
        for field in ("chapters", "decisions", "reviews"):
            records = raw.get(field)
            if not isinstance(records, dict):
                continue
            for key, value in records.items():
                if not isinstance(key, str) or not key.isascii() or not key.isdecimal() or len(key) > 18:
                    continue
                index = int(key)
                if field == "reviews":
                    try:
                        draft = _REVIEW_DRAFT.validate_python(value)
                        if all(map(is_xml_text, draft.candidate)):
                            store.reviews[index] = draft
                    except ValidationError:
                        continue
                elif isinstance(value, list) and all(isinstance(p, str) and is_xml_text(p) for p in value):
                    target = store.chapters if field == "chapters" else store.decisions
                    target[index] = list(value)
        return store

    def record(self, index: int, corrected: list[str]) -> None:
        """Record a completed chapter and atomically persist the checkpoint."""
        with self._lock:
            self.chapters[index] = list(corrected)
            self._write_locked()

    def record_review(self, index: int, draft: ReviewDraft) -> None:
        """Persist a pending candidate before offering it for review."""
        with self._lock:
            self.reviews[index] = draft
            self._write_locked()

    def record_decisions(self, decisions: dict[int, list[str]]) -> None:
        """Journal choices before publishing them so they can be replayed after interruption."""
        with self._lock:
            previous = self.decisions.copy()
            self.decisions.update(decisions)
            try:
                self._write_locked()
            except BaseException:
                self.decisions = previous
                raise

    def _write_locked(self) -> None:
        payload = json.dumps(
            {
                "source_sha256": self.source_hash,
                "settings_sha256": self.settings_hash,
                "chapters": {str(idx): paragraphs for idx, paragraphs in sorted(self.chapters.items())},
                "reviews": {
                    str(idx): _REVIEW_DRAFT.dump_python(draft, mode="json") for idx, draft in self.reviews.items()
                },
                "decisions": self.decisions,
            },
            ensure_ascii=False,
        )
        atomic_write_text(self.path, payload, prefix=".checkpoint-")

    def clear(self, indices: Iterable[int] | None = None) -> None:
        """Remove checkpointed chapters for *indices*, or every chapter when None."""
        with self._lock:
            if indices is None:
                self.chapters.clear()
                self.reviews.clear()
                self.decisions.clear()
            else:
                for index in indices:
                    self.chapters.pop(index, None)
                    self.reviews.pop(index, None)
                    self.decisions.pop(index, None)
            if self.chapters or self.reviews or self.decisions:
                self._write_locked()
            else:
                self.path.unlink(missing_ok=True)
