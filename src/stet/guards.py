"""Deterministic per-paragraph quality and drift guardrails."""

import difflib
import re
from collections import Counter
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from typing import NamedTuple

from stet.epub import inline_phrases, inline_text, language_to_bcp47, translation_hint
from stet.prompts import EditIntensity, Mode

_NUMBER_RE = re.compile(r"(?<!\d)[+−-]?\d+(?:[\u00a0\u202f]\d{3}(?!\d))*(?:[.,]\d+)*(?!\d)")
_WORD_RE = re.compile(r"[a-zA-ZÀ-ÿĀ-ž]+")
_WEB_ADDRESS = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
_LATIN_ALNUM_CHARS = "0-9A-Za-zÀ-ÿĀ-ž"
_MIN_CHECK_CHARS = 25
_MAX_WATERMARK_CHARS = 250
_NAVIGATION_LABELS = frozenset({"next", "previous", "back", "contents", "chapter", "first", "last", "home"})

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
    token = token.replace("−", "-").replace("\u00a0", "").replace("\u202f", "")
    if token.startswith(("-", "+")):
        return token[0] + _normalize_number(token[1:])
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
        # A leading zero or 1-2/4+ fractional digits is decimal; groups of 3 are thousands.
        if len(parts) == 2 and (parts[0] == "0" or len(parts[1]) != 3):
            canonical = f"{parts[0]}.{parts[1]}"
        else:
            canonical = "".join(parts)
    elif has_dot:
        parts = token.split(".")
        if len(parts) > 2:
            canonical = "".join(parts)
        elif len(parts) == 2 and parts[0] != "0" and len(parts[0]) <= 3 and parts[1] == "000":
            # Localized thousands grouping such as 1.000 or 12.000.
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


def _missing_numbers(original: str, edited: str) -> list[str]:
    """Consume each matching occurrence once, preferring the usual numeric interpretation."""
    source = _NUMBER_RE.findall(original)
    if not source:
        return []
    available = Counter(_NUMBER_RE.findall(edited))
    unmatched = []
    for token in source:
        if available[token]:
            available[token] -= 1
        else:
            unmatched.append(token)

    # A three-digit group is ambiguous. Allow a separator swap only
    # when both spellings retain it, so 3.142 never matches 3142.
    remaining = []
    for token in unmatched:
        swapped = token.translate(str.maketrans(".,", ",."))
        if available[swapped] and re.fullmatch(r"[+−-]?\d+[.,]\d{3}", token):
            available[swapped] -= 1
        else:
            remaining.append(token)
    values = Counter(_normalize_number(n) for n in available.elements())
    missing = []
    for token in remaining:
        value = _normalize_number(token)
        if values[value]:
            values[value] -= 1
        else:
            missing.append(token)
    return missing


def _is_latin_word_char(ch: str) -> bool:
    return ch.isalpha() and ord(ch) < 0x0250


def contains_term(text: str, term: str, *, case_sensitive: bool = False) -> bool:
    """Match a glossary term using Latin word boundaries while allowing adjacent CJK text."""
    if not term:
        return False
    escaped = re.escape(term)
    prefix = f"(?<![{_LATIN_ALNUM_CHARS}])" if (_is_latin_word_char(term[0]) or term[0].isdigit()) else ""
    suffix = f"(?![{_LATIN_ALNUM_CHARS}])" if (_is_latin_word_char(term[-1]) or term[-1].isdigit()) else ""
    return re.search(f"{prefix}{escaped}{suffix}", text, 0 if case_sensitive else re.IGNORECASE) is not None


def _dominant_latin_language(text: str) -> str | None:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return None
    word_set = set(words)
    scores = {lang: len(word_set & stops) for lang, stops in _LANGUAGE_STOPWORDS.items()}
    best_score = max(scores.values())
    if best_score < 2 and not (best_score == 1 and len(words) <= 15):
        return None
    leaders = [lang for lang, score in scores.items() if score == best_score]
    return leaders[0] if len(leaders) == 1 else None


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


_SCRIPT_RANGES: tuple[tuple[int, int, str], ...] = (
    (0x0041, 0x024F, "latin"),
    (0x1E00, 0x1EFF, "latin"),
    (0x0370, 0x03FF, "greek"),
    (0x1F00, 0x1FFF, "greek"),
    (0x0400, 0x052F, "cyrillic"),
    (0x2DE0, 0x2DFF, "cyrillic"),
    (0xA640, 0xA69F, "cyrillic"),
    (0x0590, 0x05FF, "hebrew"),
    (0xFB1D, 0xFB4F, "hebrew"),
    (0x0600, 0x06FF, "arabic"),
    (0x0750, 0x077F, "arabic"),
    (0x08A0, 0x08FF, "arabic"),
    (0xFB50, 0xFDFF, "arabic"),
    (0xFE70, 0xFEFF, "arabic"),
    (0x0900, 0x097F, "devanagari"),
    (0x0980, 0x09FF, "bengali"),
    (0x0E00, 0x0E7F, "thai"),
    (0x10A0, 0x10FF, "georgian"),
    (0x1100, 0x11FF, "hangul"),
    (0x3130, 0x318F, "hangul"),
    (0xAC00, 0xD7AF, "hangul"),
    (0x3040, 0x30FF, "cjk"),
    (0x31F0, 0x31FF, "cjk"),
    (0x3400, 0x4DBF, "cjk"),
    (0x4E00, 0x9FFF, "cjk"),
    (0xF900, 0xFAFF, "cjk"),
    (0x20000, 0x2FA1F, "cjk"),
)


def _script_for_char(char: str) -> str | None:
    code = ord(char)
    for start, end, script in _SCRIPT_RANGES:
        if start <= code <= end:
            return script
    return None


def _dominant_script(text: str) -> str | None:
    """Return the most common Unicode script among alphabetic characters, if any."""
    counts: dict[str, int] = {}
    for char in text:
        if not char.isalpha():
            continue
        script = _script_for_char(char)
        if script is not None:
            counts[script] = counts.get(script, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda item: item[1])[0]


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


def _copied_prose(original: str, candidate: str, target: str) -> bool:
    """Catch verbatim prose while allowing numbers, proper names and likely target-language lines."""
    original = _WEB_ADDRESS.sub("", original)
    candidate = _WEB_ADDRESS.sub("", candidate)
    words = re.findall(r"[^\W\d_]+", original)
    if not words or [w.casefold() for w in words] != re.findall(r"[^\W\d_]+", candidate.casefold()):
        return False
    if _dominant_script(original) == "cjk":
        return sum(map(len, words)) >= 5
    code = language_to_bcp47(target)
    if code and code.partition("-")[0] != "en" and words[0].casefold() in _NAVIGATION_LABELS:
        return True
    if len(words) < 2 or all(word[0].isupper() for word in words):
        return False
    return not code or _dominant_latin_language(original) != code.partition("-")[0]


class GuardIssue(NamedTuple):
    """Separate private corrective feedback from a safe, human-readable diagnostic."""

    paragraph_index: int | None
    feedback: str
    reason: str
    term: str | None = None


def iter_paragraph_guard_issues(
    originals: list[str],
    edited: list[str],
    *,
    intensity: EditIntensity = "balanced",
    glossary: dict[str, str] | None = None,
    learned_glossary: dict[str, str] | None = None,
    enforce_similarity: bool = True,
    is_translation: bool | None = None,
    mode: Mode | None = None,
    source_language: str = "",
    target_language: str = "",
) -> Iterator[GuardIssue]:
    """Yield violations in chapter order with separate editor feedback and safe diagnostics."""
    if len(originals) != len(edited):
        yield GuardIssue(
            None,
            "Return one result per input paragraph, using an empty string for a removed watermark.",
            f"paragraph count mismatch (expected {len(originals)}, got {len(edited)})",
        )
        return

    joined_orig = " ".join(originals)
    joined_edit = " ".join(edited)
    orig_script = _dominant_script(joined_orig)
    edit_script = _dominant_script(joined_edit)
    if mode == "translation":
        code = language_to_bcp47(target_language)
        detected = _dominant_latin_language(joined_orig)
        is_translation = translation_hint(source_language, target_language) is not False or bool(
            detected and code and detected != code.partition("-")[0]
        )
    elif mode == "correction":
        is_translation = False
    same_script = orig_script == edit_script
    cross_language = (
        is_translation
        if is_translation is not None
        else (same_script and orig_script == "latin" and _is_likely_cross_language_latin(joined_orig, joined_edit))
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
        yield GuardIssue(
            None,
            f"Too many paragraphs ({len(blanked_indices)}/{len(originals)}) were blanked out; "
            "only remove genuine watermarks and preserve all story paragraphs.",
            f"blanked {len(blanked_indices)} of {len(originals)} paragraphs",
        )
        return

    for idx, (orig, new) in enumerate(zip(originals, edited, strict=True)):
        copied_label = False
        if mode == "translation":
            plain = inline_text(orig, new)
            if plain is None:
                yield GuardIssue(
                    idx,
                    f"Paragraph {idx} must preserve each numbered ⟦1:phrase⟧ marker around its translation.",
                    "missing or damaged inline marker",
                )
                continue
            if is_translation:
                copied_label = any(
                    _copied_prose(a, b, target_language)
                    for a, b in zip(inline_phrases(orig), inline_phrases(new), strict=True)
                )
            orig, new = plain
        orig_clean = orig.strip()
        new_clean = new.strip()
        if not new_clean:
            if len(orig_clean) > _MAX_WATERMARK_CHARS:
                yield GuardIssue(
                    idx,
                    f"Paragraph {idx} was deleted ({len(orig_clean)} chars); "
                    "only use empty strings for short watermarks, not story paragraphs.",
                    "deleted a long paragraph",
                )
            # Intentional watermark removal slot.
            continue

        if (
            mode == "correction"
            and _dominant_script(orig_clean) != _dominant_script(new_clean)
            and (sum(c.isalpha() for c in orig_clean) >= 5 and any(c.isalpha() for c in new_clean))
        ):
            yield GuardIssue(
                idx,
                f"Paragraph {idx} changed script. Correct the existing language without translating.",
                "writing system changed",
            )
        if (
            mode == "translation"
            and is_translation
            and (copied_label or _copied_prose(orig_clean, new_clean, target_language))
        ):
            yield GuardIssue(
                idx,
                f"Paragraph {idx} appears untranslated. Translate all source prose into {target_language}, "
                "including headings and text inside numbered markers.",
                "untranslated inline label" if copied_label else "untranslated source prose",
            )

        missing_nums = _missing_numbers(orig_clean, new_clean)
        if missing_nums:
            listed = ", ".join(missing_nums[:4])
            yield GuardIssue(
                idx,
                f"Paragraph {idx} dropped or altered numbers ({listed}); preserve all original numbers.",
                f"{len(missing_nums)} missing or altered numeric values",
            )

        for terms, sensitive in ((glossary, False), (learned_glossary, True)):
            if not terms:
                continue
            for source_term, target_term in terms.items():
                src = source_term.strip()
                dst = target_term.strip()
                if (
                    src
                    and dst
                    and contains_term(orig_clean, src, case_sensitive=sensitive)
                    and not contains_term(new_clean, dst)
                ):
                    yield GuardIssue(
                        idx,
                        f"Paragraph {idx} must use '{dst}' for '{src}' per the glossary.",
                        "required form missing",
                        src,
                    )

        if len(orig_clean) < _MIN_CHECK_CHARS:
            continue

        length_ratio = len(new_clean) / len(orig_clean)
        if length_ratio < min_ratio:
            yield GuardIssue(
                idx,
                f"Paragraph {idx} was shortened too much ({length_ratio:.0%} of original length); "
                "do not summarize or omit details.",
                f"length {length_ratio:.0%} below minimum {min_ratio:.0%}",
            )
        if length_ratio > max_ratio:
            yield GuardIssue(
                idx,
                f"Paragraph {idx} expanded too much ({length_ratio:.0%} of original length); "
                "do not add new details or commentary.",
                f"length {length_ratio:.0%} above maximum {max_ratio:.0%}",
            )

        if sim_floor > 0.0:
            sim = paragraph_similarity(orig_clean, new_clean)
            if sim < sim_floor:
                yield GuardIssue(
                    idx,
                    f"Paragraph {idx} was rewritten too heavily for {intensity} intensity "
                    f"(similarity {sim:.0%}); stay closer to the original phrasing and structure.",
                    f"similarity {sim:.0%} below minimum {sim_floor:.0%}",
                )


def check_paragraph_guards(
    originals: list[str],
    edited: list[str],
    *,
    intensity: EditIntensity = "balanced",
    glossary: dict[str, str] | None = None,
    learned_glossary: dict[str, str] | None = None,
    enforce_similarity: bool = True,
    is_translation: bool | None = None,
    mode: Mode | None = None,
    source_language: str = "",
    target_language: str = "",
) -> str | None:
    """Run fast deterministic drift checks across aligned paragraphs.

    Returns actionable feedback naming the first offending paragraph, or None if valid.
    """
    issues = iter_paragraph_guard_issues(
        originals,
        edited,
        intensity=intensity,
        glossary=glossary,
        learned_glossary=learned_glossary,
        enforce_similarity=enforce_similarity,
        is_translation=is_translation,
        mode=mode,
        source_language=source_language,
        target_language=target_language,
    )
    issue = next(issues, None)
    return issue.feedback if issue is not None else None
