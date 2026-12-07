import pytest

from stet.prompts import (
    FIDELITY_SYSTEM_PROMPT,
    REVIEW_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_editor_prompt,
    build_fidelity_prompt,
    build_review_prompt,
)


def test_default_prompts_match_module_constants():
    assert build_editor_prompt() == SYSTEM_PROMPT
    assert build_review_prompt() == REVIEW_SYSTEM_PROMPT
    assert build_fidelity_prompt() == FIDELITY_SYSTEM_PROMPT


def test_editor_prompt_varies_by_intensity():
    light = build_editor_prompt(language="English", intensity="light")
    balanced = build_editor_prompt(language="English", intensity="balanced")
    deep = build_editor_prompt(language="English", intensity="deep")

    assert light != balanced
    assert balanced != deep
    assert light != deep
    assert "minimal" in light.lower() or "proofread" in light.lower()
    assert "literary" in deep.lower() or "restructure" in deep.lower()


def test_prompts_incorporate_target_language():
    editor = build_editor_prompt(language="Spanish", intensity="balanced")
    review = build_review_prompt(language="Spanish")
    fidelity = build_fidelity_prompt(language="Spanish")

    assert "Spanish" in editor
    assert "Spanish" in review
    assert "Spanish" in fidelity


def test_invalid_intensity_or_empty_language_rejected():
    with pytest.raises(ValueError, match="intensity"):
        build_editor_prompt(intensity="extreme")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="language"):
        build_editor_prompt(language="   ")


def test_prompts_incorporate_style_guide():
    guide = "Use British English spelling. Keep Japanese honorifics (-san, -kun)."
    editor = build_editor_prompt(style_guide=guide)
    review = build_review_prompt(style_guide=guide)
    fidelity = build_fidelity_prompt(style_guide=guide)

    assert guide in editor
    assert guide in review
    assert guide in fidelity
    assert build_editor_prompt(style_guide="   ") == SYSTEM_PROMPT
