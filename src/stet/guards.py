"""Deterministic per-paragraph quality and drift guardrails."""

import difflib
import re

from stet.prompts import EditIntensity

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_MIN_CHECK_CHARS = 25

_LENGTH_BOUNDS: dict[EditIntensity, tuple[float, float]] = {
    "light": (0.70, 1.35),
    "balanced": (0.55, 1.65),
    "deep": (0.45, 2.00),
}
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
) -> tuple[int | None, str] | None:
    """Run fast deterministic drift checks across aligned paragraphs.

    Returns ``(paragraph_index, feedback)`` for the first offending paragraph (or ``(None, feedback)``
    for a chapter-level count mismatch), or ``None`` if valid.
    """
    if len(originals) != len(edited):
        return (None, "Return one result per input paragraph, using an empty string for a removed watermark.")

    same_script = is_latin_dominant(" ".join(originals)) and is_latin_dominant(" ".join(edited))
    min_ratio, max_ratio = _LENGTH_BOUNDS[intensity] if same_script else _CROSS_SCRIPT_LENGTH_BOUNDS
    sim_floor = _SIMILARITY_FLOOR[intensity] if (same_script and enforce_similarity) else 0.0

    for idx, (orig, new) in enumerate(zip(originals, edited, strict=True)):
        orig_clean = orig.strip()
        new_clean = new.strip()
        if not new_clean:
            # Intentional watermark removal slot.
            continue

        orig_numbers = set(_NUMBER_RE.findall(orig_clean))
        if orig_numbers:
            new_numbers = set(_NUMBER_RE.findall(new_clean))
            missing_nums = sorted(orig_numbers - new_numbers)
            if missing_nums:
                listed = ", ".join(missing_nums[:4])
                return (idx, f"Paragraph {idx} dropped or altered numbers ({listed}); preserve all original numbers.")

        if glossary:
            orig_lower = orig_clean.lower()
            new_lower = new_clean.lower()
            for source_term, target_term in glossary.items():
                src = source_term.strip()
                dst = target_term.strip()
                if src and dst and src.lower() in orig_lower and dst.lower() not in new_lower:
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
    )
    return issue[1] if issue is not None else None
