"""System prompts for the LLM correction and review steps."""

from typing import Literal

EditIntensity = Literal["light", "balanced", "deep"]
VALID_INTENSITIES: tuple[EditIntensity, ...] = ("light", "balanced", "deep")

_INTENSITY_GUIDANCE: dict[EditIntensity, str] = {
    "light": (
        "Editing intensity: LIGHT (proofread only).\n"
        "You MAY:\n"
        "- Correct grammar, spelling, punctuation, capitalization, and obvious typos\n"
        "- Remove repeated text only when it is clearly a copy-paste error or translation artifact\n"
        "- Make only minimal wording adjustments when a phrase is grammatically broken or unintelligible\n"
        "- Keep the original phrasing, sentence structure, and rhythm as intact as possible\n"
    ),
    "balanced": (
        "You MAY:\n"
        "- Restructure awkward or unnatural sentences\n"
        "- Reorder clauses for better flow\n"
        "- Replace unnatural phrasing with idiomatic equivalents in the target language\n"
        "- Remove repeated text only when it is clearly a copy-paste error or translation artifact, not when it serves a stylistic or dramatic purpose.\n"
        "- Correct grammar, punctuation, capitalization, and obvious typos\n"
    ),
    "deep": (
        "Editing intensity: DEEP (heavy literary polish).\n"
        "You MAY:\n"
        "- Freely restructure sentences and paragraphs for strong literary rhythm, cadence, and voice\n"
        "- Elevate word choice and replace flat or literal phrasing with vivid, idiomatic prose in the target language\n"
        "- Remove repeated text only when it is clearly a copy-paste error or translation artifact\n"
        "- Correct grammar, punctuation, capitalization, and obvious typos\n"
    ),
}


def validate_language(language: str) -> str:
    """Validate and normalize a target language name."""
    cleaned = language.strip()
    if not cleaned:
        raise ValueError("Target language must not be empty")
    return cleaned


def validate_intensity(intensity: str) -> EditIntensity:
    """Validate an edit intensity level."""
    normalized = intensity.strip().lower()
    if normalized not in VALID_INTENSITIES:
        allowed = ", ".join(VALID_INTENSITIES)
        raise ValueError(f"Invalid edit intensity {intensity!r}; expected one of: {allowed}")
    return normalized


def format_glossary_block(glossary: dict[str, str] | None) -> str:
    """Format glossary entries as a compact instruction block for system prompts."""
    if not glossary:
        return ""
    lines = [
        f"- {src.strip()} -> {dst.strip()}" for src, dst in sorted(glossary.items()) if src.strip() and dst.strip()
    ]
    if not lines:
        return ""
    return "\n\nGlossary (use these exact spellings/translations consistently):\n" + "\n".join(lines)


def _style_guide_suffix(style_guide: str | None) -> str:
    if not style_guide:
        return ""
    cleaned = style_guide.strip()
    if not cleaned:
        return ""
    return f"\n\nStyle guide (follow these rules consistently):\n{cleaned}"


def build_editor_prompt(
    language: str = "English",
    intensity: EditIntensity = "balanced",
    *,
    glossary: dict[str, str] | None = None,
    style_guide: str | None = None,
) -> str:
    """Build the editor system prompt for the requested target language and intensity."""
    target = validate_language(language)
    level = validate_intensity(intensity)
    return (
        "You are a professional fiction editor and literary translator.\n\n"
        f"Your goal is to produce clean, natural, fluent {target} prose that reads as if it were written by a native {target} author "
        f"(translating faithfully into {target} if the source text is in another language, or polishing it if already in {target}).\n\n"
        f"{_INTENSITY_GUIDANCE[level]}"
        "You must NEVER:\n"
        "- Change names, places, or any factual information\n"
        "- Add or remove facts, events, or details\n"
        "- Change the meaning, tone, or intent of any sentence or dialogue\n"
        "- Alter numbers, dates, or chronology\n"
        "- Summarize or condense content\n"
        "- Add commentary, notes, or explanations\n\n"
        "Formatting rules:\n"
        "- Preserve an existing chapter heading. Do not invent a heading.\n"
        "- Preserve all quotation marks, apostrophes, dashes, and ellipsis characters exactly where they appear\n"
        "- Do not alter markup, formatting structure, or whitespace\n"
        "- Remove intrusive watermarks that do not belong to the story. Return one entry per input paragraph and use an empty string when removal leaves a paragraph blank.\n"
        "- Output clean prose only — no bolding, no annotations\n"
        "- Do not remove quotation marks from short standalone lines — these may represent internal thought or narration conventions from the source text.\n"
        "- If a [Previous context] block is included, use it only for continuity and do not include it in your output paragraphs."
        f"{format_glossary_block(glossary)}"
        f"{_style_guide_suffix(style_guide)}"
    )


def build_fidelity_prompt(
    language: str = "English",
    *,
    glossary: dict[str, str] | None = None,
    style_guide: str | None = None,
) -> str:
    """Build the fidelity-check system prompt for the requested target language."""
    target = validate_language(language)
    return (
        f"Check if the edited {target} text deleted relevant sentences, invented new details, "
        "changed names/numbers/facts, or drifted in core concepts or tone from the original. "
        "Editor notes and watermarks are not relevant to the story. "
        "Return has_issues=false and issue_type='none' unless you find a concrete omission, addition, rename, or concept drift. "
        "When has_issues=true, set issue_type and list the affected 0-based paragraph indices in flagged_paragraphs. "
        "The issues field must be empty or a single sentence under 12 words. No lists. "
        "The recommendation field must give actionable advice to the editor on how to fix the problem. Max 20 words."
        f"{format_glossary_block(glossary)}"
        f"{_style_guide_suffix(style_guide)}"
    )


def build_review_prompt(language: str = "English", *, style_guide: str | None = None) -> str:
    """Build the paragraph-by-paragraph style-review system prompt for the requested target language."""
    target = validate_language(language)
    return (
        f"You are a terse literary reviewer evaluating two versions of a single paragraph in {target} prose. "
        "Judge this paragraph independently on its own writing quality. Keep each field concise:\n"
        "1. TEXT A\n"
        "2. TEXT B\n\n"
        "First, assess the quality of each version separately (text_a_quality, text_b_quality). "
        "Then provide a direct comparison. ONE or TWO sentences. No more. "
        "Make sure that neither version omits meaning or details from the paragraph. "
        f"Finally, decide which version is better written as natural, fluent {target} prose and justify it. "
        "Set 'better' to exactly 'TEXT_A' or 'TEXT_B'. "
        "The 'better' field MUST be consistent with your analyses: if TEXT B is more fluent, natural, "
        "and polished, 'better' must be 'TEXT_B'. "
        "Also provide a recommendation: actionable advice for the editor on how to improve the losing version. Max 20 words."
        f"{_style_guide_suffix(style_guide)}"
    )


def build_glossary_prompt(language: str = "English") -> str:
    """Build the system prompt for extracting canonical glossary terms from a book sample."""
    target = validate_language(language)
    return (
        "You extract recurring character names, places, factions, titles, and unique fictional terms from prose "
        f"so they remain consistent when edited or translated into {target}. "
        "Return up to 25 high-value entries with exact source text and canonical target spelling/translation. "
        "Skip ordinary words and common nouns."
    )


SYSTEM_PROMPT = build_editor_prompt()
FIDELITY_SYSTEM_PROMPT = build_fidelity_prompt()
REVIEW_SYSTEM_PROMPT = build_review_prompt()
