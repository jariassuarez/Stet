"""Cross-chapter glossary storage, prompt formatting, and candidate extraction."""

import json
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from stet.config import config_dir

# Mid-sentence capitalized words (at least 3 letters) that are not preceded by sentence-ending punctuation.
_MID_SENTENCE_PROPER_RE = re.compile(r"(?<![.!?\n\"'“‘]\s)(?<!^)\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b")
_STOPWORDS = frozenset(
    {
        "The",
        "And",
        "But",
        "For",
        "Nor",
        "Yet",
        "However",
        "Although",
        "Because",
        "Meanwhile",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
        "Chapter",
        "Part",
        "Book",
        "Volume",
        "Prologue",
        "Epilogue",
    }
)


@dataclass
class Glossary:
    """Canonical term mappings preserved across chapters."""

    entries: dict[str, str] = field(default_factory=dict)


def glossary_path(book_path: Path) -> Path:
    """Return the default per-book glossary path inside ~/.config/stet/glossaries/."""
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", book_path.stem).strip("_") or "book"
    return config_dir() / "glossaries" / f"{safe_stem}.json"


def load_glossary(path: Path) -> Glossary:
    """Load a JSON glossary file ({source: target}), or return an empty Glossary if absent."""
    if not path.is_file():
        return Glossary()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in glossary file {path}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Glossary file {path} must contain a JSON object")
    entries: dict[str, str] = {}
    for key, val in raw.items():
        if isinstance(key, str) and isinstance(val, str) and key.strip() and val.strip():
            entries[key.strip()] = val.strip()
    return Glossary(entries=entries)


def save_glossary(glossary: Glossary, path: Path) -> Path:
    """Atomically write a glossary JSON file with owner-only permissions on POSIX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(path.parent, 0o700)
    payload = json.dumps(glossary.entries, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".glossary-", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        if os.name == "posix":
            os.chmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def format_glossary_block(entries: dict[str, str] | None) -> str:
    """Format glossary entries as a compact instruction block for system prompts."""
    if not entries:
        return ""
    lines = [f"- {src.strip()} -> {dst.strip()}" for src, dst in sorted(entries.items()) if src.strip() and dst.strip()]
    if not lines:
        return ""
    return "\n\nGlossary (use these exact spellings/translations consistently):\n" + "\n".join(lines)


def extract_glossary_candidates(paragraphs: list[str], *, min_count: int = 3, limit: int = 30) -> list[str]:
    """Extract recurring mid-sentence proper nouns/terms to help seed a glossary."""
    counts: Counter[str] = Counter()
    for paragraph in paragraphs:
        for match in _MID_SENTENCE_PROPER_RE.finditer(paragraph):
            term = match.group(1).strip()
            if term in _STOPWORDS:
                continue
            counts[term] += 1
    ranked = [term for term, count in counts.most_common() if count >= min_count]
    return ranked[:limit]
