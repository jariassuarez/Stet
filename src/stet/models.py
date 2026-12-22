"""Pydantic models for structured LLM responses."""

from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, OnErrorOmit, create_model


class CorrectedChapter(BaseModel):
    """Structured response format for corrected chapter text."""

    paragraphs: list[str]


class DiscoveredName(BaseModel):
    kind: Literal["character", "place"]
    source: str
    target: str


# Discovery is optional. A malformed suggestion must not invalidate an otherwise usable edit.
_NameList = Annotated[
    list[OnErrorOmit[DiscoveredName]],
    BeforeValidator(lambda value: value if isinstance(value, list) else []),
]


class NamedChapter(BaseModel):
    names: _NameList = Field(default_factory=list)
    paragraphs: list[str]


@lru_cache(maxsize=32)
def translation_schema(count: int, *, names: bool = False) -> type[BaseModel]:
    """Reserve one required string for each paragraph, including repeated short lines."""
    fields: dict[str, Any] = {}
    if names:
        fields["names"] = (_NameList, Field(default_factory=list))
    fields.update({f"p{i}": (str, ...) for i in range(count)})
    return create_model("Translation", __config__=ConfigDict(extra="forbid"), **fields)


class FidelityCheck(BaseModel):
    """Structured response format for fidelity check results."""

    has_issues: bool = Field(
        description="Whether the corrected text has factual changes, omissions, or name alterations compared to the original"
    )
    issue_type: Literal["none", "omission", "addition", "name_or_number", "concept_drift", "tone_shift"] = Field(
        default="none",
        description="Primary category of fidelity issue, or 'none' if has_issues is false.",
    )
    flagged_paragraphs: list[int] = Field(
        default_factory=list,
        description="Zero-based paragraph indices where fidelity issues occurred, or empty if none.",
    )
    issues: str = Field(description="Terse description, max 15 words. No bullet points. Empty if has_issues is false.")
    recommendation: str = Field(
        description="Actionable advice for the editor on how to fix the problems. Max 20 words."
    )


class ReviewVerdict(BaseModel):
    """Structured response format for chapter review verdicts."""

    text_a_quality: str = Field(description="Brief assessment of TEXT A's fluency, grammar, and style")
    text_b_quality: str = Field(description="Brief assessment of TEXT B's fluency, grammar, and style")
    comparison: str = Field(description="Direct comparison of the two versions")
    better: Literal["TEXT_A", "TEXT_B"]
    reasoning: str = Field(description="Concise final justification. MUST be consistent with the 'better' field.")
    recommendation: str = Field(
        description="Actionable advice for the editor on how to improve the losing version. Max 20 words."
    )


class GlossaryEntry(BaseModel):
    """Single source-to-target terminology mapping proposed for a book glossary."""

    source: str = Field(description="Original name, place, or recurring term as written in the source text")
    target: str = Field(description="Canonical spelling or translation to use consistently in the target language")


class GlossaryExtraction(BaseModel):
    """Structured list of recurring proper nouns and terminology for a book glossary."""

    entries: list[GlossaryEntry] = Field(default_factory=list)
