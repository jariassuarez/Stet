import pytest

from stet.prompts import (
    FIDELITY_SYSTEM_PROMPT,
    REVIEW_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    VALID_INTENSITIES,
    build_editor_prompt,
    build_fidelity_prompt,
    build_glossary_prompt,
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
    assert "Spanish" in build_glossary_prompt(language="Spanish")


@pytest.mark.parametrize("intensity", VALID_INTENSITIES)
def test_correction_is_primary_and_translation_is_explicit(intensity):
    prompt = build_editor_prompt("Japanese", intensity)
    assert "Correct" in prompt and "Do not translate" in prompt
    assert "already in Japanese" in prompt
    assert "unchanged" in prompt
    translated = build_editor_prompt("Japanese", intensity, mode="translation")
    assert "Translate every source paragraph into Japanese" in translated
    assert "one string per input paragraph" in translated
    assert "one string per input paragraph" in prompt
    assert "empty string" in prompt
    assert "Previous context" in prompt


@pytest.mark.parametrize("build", [build_review_prompt, build_fidelity_prompt, build_glossary_prompt])
def test_other_roles_support_same_language_correction(build):
    prompt = build("Spanish")
    assert "correction" in prompt.lower()
    assert "already in Spanish" in prompt


def test_fidelity_prompt_covers_the_response_schema():
    from stet.models import FidelityCheck

    prompt = build_fidelity_prompt("German")
    schema = FidelityCheck.model_json_schema()["properties"]
    for field in schema:
        assert field in prompt
    for issue_type in schema["issue_type"]["enum"]:
        assert issue_type in prompt
    translated = build_fidelity_prompt("German", mode="translation")
    assert "untranslated" in translated and "concept_drift" in translated
    assert "zero-based" in translated
    assert "zero-based" in prompt


def test_glossary_prompt_describes_empty_and_populated_results():
    prompt = build_glossary_prompt("English")
    assert "verbatim" in prompt
    assert "source" in prompt and "target" in prompt
    assert "25" in prompt and "empty" in prompt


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


@pytest.mark.parametrize(
    "build", [build_editor_prompt, build_review_prompt, build_fidelity_prompt, build_glossary_prompt]
)
def test_explicit_modes_keep_translation_out_of_correction(build):
    correction = build("French")
    assert "do not translate" in correction.lower()
    translation = build("French", mode="translation")
    assert "translation" in translation.lower()
    assert "French" in translation
    assert correction != translation


def test_translation_reviewer_identifies_language_before_comparing_style():
    prompt = build_review_prompt("French", mode="translation")
    assert "language" in prompt and "text_a_quality" in prompt and "text_b_quality" in prompt
    assert "only A is in French, choose TEXT_A" in prompt
    assert "only B is in French, choose TEXT_B" in prompt
    assert "only A is in French" not in build_review_prompt("French")
