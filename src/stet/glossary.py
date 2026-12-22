"""Cross-chapter glossary storage, prompt formatting, and candidate extraction."""

import hashlib
import json
import re
import threading
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from stet.config import config_dir
from stet.epub import language_to_bcp47
from stet.guards import contains_term
from stet.prompts import Mode, format_glossary_block
from stet.utils import atomic_write_text

__all__ = [
    "Glossary",
    "LearnedGlossary",
    "extract_glossary_candidates",
    "format_glossary_block",
    "glossary_path",
    "load_glossary",
    "save_glossary",
]

# Unicode-aware words of at least three letters; capitalization is checked in Python
# because the stdlib re module has no Unicode uppercase property class.
_WORD_RE = re.compile(r"[^\W\d_]{3,}")
_SENTENCE_END = frozenset(".!?")
_DIALOGUE_OPENERS = frozenset("\"'“‘")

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
    digest = hashlib.sha256(str(book_path.resolve()).encode("utf-8")).hexdigest()[:8]
    return config_dir() / "glossaries" / f"{safe_stem}-{digest}.json"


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
    payload = json.dumps(glossary.entries, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return atomic_write_text(path, payload, prefix=".glossary-", owner_only=True)


_PRONOUNS = frozenset(
    [
        "i",
        "me",
        "my",
        "we",
        "us",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "it",
        "its",
        "they",
        "them",
        "their",
    ]
)


class LearnedGlossary:
    """Names confirmed by accepted prose for one book, mode and target language."""

    def __init__(self, book: Path, mode: Mode, language: str, manual: dict[str, str] | None = None) -> None:
        scope: str = mode
        if mode == "translation":
            digest = hashlib.sha256(language.strip().casefold().encode()).hexdigest()[:12]
            scope = f"translation-{digest}"
        self.path = glossary_path(book).with_suffix(f".{scope}.auto.json")
        self._mode = mode
        self._manual = {term.casefold() for term in manual or {}}
        self.lock = threading.RLock()
        self._french = mode == "translation" and (language_to_bcp47(language) or "").split("-")[0] == "fr"
        self._entries = {k: self._canonical(v) for k, v in load_glossary(self.path).entries.items()}
        self.revision = 0

    def _canonical(self, target: str) -> str:
        # A previous sentence can supply an article or contraction, e.g. "au Palais Royal".
        # Keep capitalized articles that are part of names such as "Le Havre".
        if self._french:
            core = re.sub(r"^(?:(?:au|aux|du|des|le|la|les|un|une|de|en|à) |[ld]['’])", "", target)
            if core and core[0].isupper():
                return core
        return target

    @property
    def entries(self) -> dict[str, str]:
        with self.lock:
            return {k: v for k, v in self._entries.items() if k.casefold() not in self._manual}

    def relevant(self, text: str) -> dict[str, str]:
        """Only send terms used in this request, even for very long books."""
        return {k: v for k, v in self.entries.items() if k in text and contains_term(text, k, case_sensitive=True)}

    def forget(self, source: str | None = None) -> None:
        """Remove one learned spelling or clear the current book and language."""
        with self.lock:
            updated = {k: v for k, v in self._entries.items() if source and k.casefold() != source.casefold()}
            if updated != self._entries:
                save_glossary(Glossary(updated), self.path)
                self._entries = updated
                self.revision += 1

    def learn(self, originals: list[str], edited: list[str], proposed: dict[str, str]) -> int:
        """Require actual aligned occurrences and never replace established mappings."""
        if not proposed or len(originals) != len(edited):
            return 0
        with self.lock:
            known = self._manual | {k.casefold() for k in self._entries}
            new: dict[str, str] = {}
            for source, suggested in proposed.items():
                target = self._canonical(suggested)
                if source.casefold() in known or not all(_valid_name(v) for v in (source, target)):
                    continue
                if source.islower() or source.casefold() in _PRONOUNS:
                    continue
                if self._mode == "correction" and source != target:
                    continue
                matches = [i for i, p in enumerate(originals) if contains_term(p, source, case_sensitive=True)]
                if not matches:
                    continue
                if source.casefold() != target.casefold() and any(contains_term(originals[i], target) for i in matches):
                    continue
                if not all(contains_term(edited[i], target) for i in matches):
                    continue
                if not any(target in edited[i] for i in matches):
                    continue
                new[source] = target
                known.add(source.casefold())
            if new:
                updated = self._entries | new
                save_glossary(Glossary(updated), self.path)
                self._entries = updated
                self.revision += 1
            return len(new)


def _valid_name(value: str) -> bool:
    return (
        0 < len(value) <= 100
        and value not in _STOPWORDS
        and value.isprintable()
        and any(ch.isalpha() for ch in value)
        and not any(ch in value for ch in "⟦⟧<>[]{}:/=")
    )


def extract_glossary_candidates(paragraphs: list[str], *, min_count: int = 3, limit: int = 30) -> list[str]:
    """Extract recurring mid-sentence proper nouns/terms to help seed a glossary."""
    counts: Counter[str] = Counter()
    for paragraph in paragraphs:
        for term in _iter_mid_sentence_terms(paragraph):
            if term in _STOPWORDS:
                continue
            counts[term] += 1
    ranked = [term for term, count in counts.most_common() if count >= min_count]
    return ranked[:limit]


def _is_capitalized_word(word: str) -> bool:
    """Return True for a title-case word such as Kurogane, Élodie, or François."""
    return word[:1].isupper() and word[1:].islower()


def _follows_sentence_boundary(paragraph: str, start: int) -> bool:
    """Return True when the text before start opens a sentence, dialogue, or new line."""
    preceding = paragraph[:start]
    trimmed = preceding.rstrip()
    if not trimmed or trimmed[-1] in _SENTENCE_END or trimmed[-1] in _DIALOGUE_OPENERS:
        return True
    return preceding.rstrip(" \t").endswith(("\n", "\r"))


def _iter_mid_sentence_terms(paragraph: str) -> Iterator[str]:
    """Yield capitalized words, pairing adjacent title-case words into one term."""
    words = list(_WORD_RE.finditer(paragraph))
    position = 0
    while position < len(words):
        first = words[position]
        if not _is_capitalized_word(first.group()) or _follows_sentence_boundary(paragraph, first.start()):
            position += 1
            continue
        term = first.group()
        next_position = position + 1
        if next_position < len(words):
            second = words[next_position]
            gap = paragraph[first.end() : second.start()]
            if not gap.strip(" \t") and _is_capitalized_word(second.group()):
                term = f"{term} {second.group()}"
                next_position += 1
        yield term
        position = next_position
