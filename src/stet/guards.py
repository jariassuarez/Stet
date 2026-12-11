"""Deterministic per-paragraph quality and drift guardrails."""

import difflib
import re
from decimal import Decimal, InvalidOperation

from stet.prompts import EditIntensity

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_WORD_RE = re.compile(r"[a-zA-ZÀ-ÿĀ-ž]+")
_MIN_CHECK_CHARS = 25
_MAX_WATERMARK_CHARS = 250

_LANGUAGE_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({"the", "and", "that", "with", "from", "this", "have", "were", "they", "their", "was", "for"}),
    "es": frozenset({"los", "las", "una", "pero", "como", "para", "por", "con", "del", "que", "entre", "fue"}),
    "fr": frozenset({"les", "des", "dans", "pour", "avec", "mais", "une", "est", "sur", "pas", "qui", "que"}),
    "de": frozenset({"der", "die", "das", "und", "nicht", "mit", "auf", "den", "dem", "ein", "eine", "war"}),
    "it": frozenset({"che", "della", "degli", "nella", "con", "per", "una", "gli", "nel", "non", "sono", "era"}),
    "pt": frozenset({"uma", "com", "não", "para", "por", "dos", "das", "que", "como", "mais", "foi", "entre"}),
    "nl": frozenset({"het", "een", "van", "dat", "met", "niet", "voor", "zijn", "aan", "ook", "maar", "door"}),
    "pl": frozenset({"nie", "się", "jest", "oraz", "przez", "jako", "tylko", "który", "było", "jego", "tego", "ale"}),
    "sv": frozenset({"och", "att", "det", "som", "med", "inte", "för", "den", "till", "var", "från", "eller"}),
    "tr": frozenset({"bir", "ile", "için", "olan", "daha", "olarak", "gibi", "kadar", "ancak", "sonra", "ama"}),
}


def _normalize_number(token: str) -> str:
    """Normalize localized integer/decimal tokens while preserving numeric value."""
    has_dot = "." in token
    has_comma = "," in token
    if has_dot and has_comma:
        # Whichever separator appears last is the decimal separator (e.g. 1,234.50 or 1.234,50).
        if token.rfind(".") > token.rfind(","):
            canonical = token.replace(",", "")
        else:
            canonical = token.replace(".", "").replace(",", ".")
    elif has_comma:
        parts = token.split(",")
        # Single comma with 1-2 fractional digits (or >3) is decimal; groups of 3 are thousands.
        canonical = f"{parts[0]}.{parts[1]}" if len(parts) == 2 and len(parts[1]) != 3 else "".join(parts)
    elif has_dot:
        parts = token.split(".")
        if len(parts) == 2 and len(parts[1]) != 3:
            canonical = token
        elif len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3):
            canonical = "".join(parts)
        else:
            canonical = token
    else:
        canonical = token

    try:
        dec = Decimal(canonical).normalize()
        # Avoid scientific notation like '1E+3' for integers.
        return format(dec, "f")
    except InvalidOperation:
        return token


def _is_latin_word_char(ch: str) -> bool:
    return ch.isalpha() and ord(ch) < 0x0250


def _contains_term(text: str, term: str) -> bool:
    escaped = re.escape(term)
    prefix = r"\b" if (_is_latin_word_char(term[0]) or term[0].isdigit()) else ""
    suffix = r"\b" if (_is_latin_word_char(term[-1]) or term[-1].isdigit()) else ""
    return re.search(f"{prefix}{escaped}{suffix}", text, re.IGNORECASE) is not None


def _dominant_latin_language(text: str) -> str | None:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return None
    word_set = set(words)
    scores = {lang: len(word_set & stops) for lang, stops in _LANGUAGE_STOPWORDS.items()}
    best_lang, best_score = max(scores.items(), key=lambda item: item[1])
    if best_score < 2:
        # Allow single strong stopword match only for very short inputs.
        if best_score == 1 and len(words) <= 15:
            tied = [lang for lang, score in scores.items() if score == best_score]
            return best_lang if len(tied) == 1 else None
        return None
    return best_lang


def _is_likely_cross_language_latin(original_text: str, edited_text: str) -> bool:
    orig_lang = _dominant_latin_language(original_text)
    edit_lang = _dominant_latin_language(edited_text)
    if orig_lang is not None and edit_lang is not None and orig_lang != edit_lang:
        return True
    # Also detect translation when one side clearly matches a known Latin language and the other doesn't
    # (e.g., English -> Romanian/Vietnamese/Indonesian where the target isn't in _LANGUAGE_STOPWORDS).
    if orig_lang is not None and edit_lang is None:
        edit_words = {w.lower() for w in _WORD_RE.findall(edited_text)}
        if len(edit_words) >= 6 and len(edit_words & _LANGUAGE_STOPWORDS[orig_lang]) == 0:
            return True
    if edit_lang is not None and orig_lang is None:
        orig_words = {w.lower() for w in _WORD_RE.findall(original_text)}
        if len(orig_words) >= 6 and len(orig_words & _LANGUAGE_STOPWORDS[edit_lang]) == 0:
            return True
    return False


_LENGTH_BOUNDS: dict[EditIntensity, tuple[float, float]] = {
    "light": (0.70, 1.35),
    "balanced": (0.55, 1.65),
    "deep": (0.45, 2.00),
}
_CROSS_LANGUAGE_LENGTH_BOUNDS: tuple[float, float] = (0.40, 2.20)
_CROSS_SCRIPT_LENGTH_BOUNDS: tuple[float, float] = (0.30, 3.00)

_SIMILARITY_FLOOR: dict[EditIntensity, float] = {
    "light": 0.65,
    "balanced": 0.30,
    "deep": 0.0,
}


def is_latin_dominant(text: str) -> bool:
    """Return True if at least 70% of alphabetic characters are Latin script."""
    alpha = [ch for ch in text if ch.isalpha()]
    if not alpha:
        return True
    latin = sum(1 for ch in alpha if ord(ch) < 0x0250)
    return (latin / len(alpha)) >= 0.70


def paragraph_similarity(original: str, edited: str) -> float:
    """Return a 0..1 similarity ratio between two paragraph strings."""
    return difflib.SequenceMatcher(None, original, edited).ratio()


def find_paragraph_guard_issue(
    originals: list[str],
    edited: list[str],
    *,
    intensity: EditIntensity = "balanced",
    glossary: dict[str, str] | None = None,
    enforce_similarity: bool = True,
    is_translation: bool | None = None,
) -> tuple[int | None, str] | None:
    """Run fast deterministic drift checks across aligned paragraphs.

    Returns ``(paragraph_index, feedback)`` for the first offending paragraph (or ``(None, feedback)``
    for a chapter-level count mismatch), or ``None`` if valid.
    """
    if len(originals) != len(edited):
        return (None, "Return one result per input paragraph, using an empty string for a removed watermark.")

    joined_orig = " ".join(originals)
    joined_edit = " ".join(edited)
    same_script = is_latin_dominant(joined_orig) and is_latin_dominant(joined_edit)
    cross_language = (
        is_translation
        if is_translation is not None
        else (same_script and _is_likely_cross_language_latin(joined_orig, joined_edit))
    )
    if not same_script:
        min_ratio, max_ratio = _CROSS_SCRIPT_LENGTH_BOUNDS
    elif cross_language:
        min_ratio, max_ratio = _CROSS_LANGUAGE_LENGTH_BOUNDS
    else:
        min_ratio, max_ratio = _LENGTH_BOUNDS[intensity]
    sim_floor = _SIMILARITY_FLOOR[intensity] if (same_script and not cross_language and enforce_similarity) else 0.0

    # Prevent models from wiping out a chapter by returning empty strings for non-watermark paragraphs.
    blanked_indices = [i for i, (o, n) in enumerate(zip(originals, edited, strict=True)) if o.strip() and not n.strip()]
    if len(originals) >= 3 and len(blanked_indices) > len(originals) / 2:
        return (
            blanked_indices[0],
            f"Too many paragraphs ({len(blanked_indices)}/{len(originals)}) were blanked out; "
            "only remove genuine watermarks and preserve all story paragraphs.",
        )

    for idx, (orig, new) in enumerate(zip(originals, edited, strict=True)):
        orig_clean = orig.strip()
        new_clean = new.strip()
        if not new_clean:
            if len(orig_clean) > _MAX_WATERMARK_CHARS:
                return (
                    idx,
                    f"Paragraph {idx} was deleted ({len(orig_clean)} chars); "
                    "only use empty strings for short watermarks, not story paragraphs.",
                )
            # Intentional watermark removal slot.
            continue

        orig_numbers = _NUMBER_RE.findall(orig_clean)
        if orig_numbers:
            new_norm = {_normalize_number(n) for n in _NUMBER_RE.findall(new_clean)}
            missing_nums = sorted({n for n in orig_numbers if _normalize_number(n) not in new_norm})
            if missing_nums:
                listed = ", ".join(missing_nums[:4])
                return (idx, f"Paragraph {idx} dropped or altered numbers ({listed}); preserve all original numbers.")

        if glossary:
            for source_term, target_term in glossary.items():
                src = source_term.strip()
                dst = target_term.strip()
                if src and dst and _contains_term(orig_clean, src) and not _contains_term(new_clean, dst):
                    return (idx, f"Paragraph {idx} must use '{dst}' for '{src}' per the glossary.")

        if len(orig_clean) < _MIN_CHECK_CHARS:
            continue

        length_ratio = len(new_clean) / len(orig_clean)
        if length_ratio < min_ratio:
            return (
                idx,
                f"Paragraph {idx} was shortened too much ({length_ratio:.0%} of original length); "
                "do not summarize or omit details.",
            )
        if length_ratio > max_ratio:
            return (
                idx,
                f"Paragraph {idx} expanded too much ({length_ratio:.0%} of original length); "
                "do not add new details or commentary.",
            )

        if sim_floor > 0.0:
            sim = paragraph_similarity(orig_clean, new_clean)
            if sim < sim_floor:
                return (
                    idx,
                    f"Paragraph {idx} was rewritten too heavily for {intensity} intensity "
                    f"(similarity {sim:.0%}); stay closer to the original phrasing and structure.",
                )

    return None


def check_paragraph_guards(
    originals: list[str],
    edited: list[str],
    *,
    intensity: EditIntensity = "balanced",
    glossary: dict[str, str] | None = None,
    enforce_similarity: bool = True,
    is_translation: bool | None = None,
) -> str | None:
    """Run fast deterministic drift checks across aligned paragraphs.

    Returns actionable feedback naming the first offending paragraph, or None if valid.
    """
    issue = find_paragraph_guard_issue(
        originals,
        edited,
        intensity=intensity,
        glossary=glossary,
        enforce_similarity=enforce_similarity,
        is_translation=is_translation,
    )
    return issue[1] if issue is not None else None
