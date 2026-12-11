import pytest

from stet.glossary import (
    Glossary,
    extract_glossary_candidates,
    format_glossary_block,
    load_glossary,
    save_glossary,
)
from stet.prompts import build_editor_prompt, build_fidelity_prompt


def test_save_and_load_glossary(tmp_path):
    path = tmp_path / "glossaries" / "novel.json"
    g = Glossary(entries={"Kurogane": "Kurogane", "Shogunate": "Shogunate"})
    save_glossary(g, path)
    loaded = load_glossary(path)
    assert loaded.entries == g.entries


def test_load_missing_glossary_returns_empty(tmp_path):
    assert load_glossary(tmp_path / "missing.json").entries == {}


def test_load_corrupt_glossary_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{invalid", encoding="utf-8")
    with pytest.raises(ValueError, match="glossary"):
        load_glossary(bad)


def test_format_glossary_and_prompt_injection():
    entries = {"Kurogane": "Kurogane", "Aether": "Ether"}
    block = format_glossary_block(entries)
    assert "Kurogane -> Kurogane" in block
    assert "Aether -> Ether" in block

    editor_prompt = build_editor_prompt(glossary=entries)
    fidelity_prompt = build_fidelity_prompt(glossary=entries)
    assert "Aether -> Ether" in editor_prompt
    assert "Aether -> Ether" in fidelity_prompt


def test_extract_glossary_candidates_finds_repeated_mid_sentence_names():
    paragraphs = [
        "They met Kurogane at the gate of Valoria before dusk.",
        "Later, Kurogane spoke with Lady Seraphina inside Valoria.",
        "Everyone knew Kurogane would defend Valoria to the end.",
    ]
    candidates = extract_glossary_candidates(paragraphs, min_count=3)
    assert "Kurogane" in candidates
    assert "Valoria" in candidates
    assert "Seraphina" not in candidates


def test_extract_glossary_candidates_finds_accented_names():
    paragraphs = [
        "They asked Élodie about the map.",
        "Later Élodie returned with José.",
        "Then Élodie and José left, and François waved at José.",
        "Later, François waited near José.",
    ]
    candidates = extract_glossary_candidates(paragraphs, min_count=2)
    assert "Élodie" in candidates
    assert "José" in candidates
    assert "François" in candidates


def test_extract_glossary_candidates_rejects_dialogue_and_line_openers():
    paragraphs = [
        '"Kurogane, wait!" she called.',
        "'Kurogane!' he shouted.",
        "“Kurogane,” she whispered.",
        "The end.  Kurogane left the room.",
        "A new line\nKurogane returned.",
    ]
    assert extract_glossary_candidates(paragraphs, min_count=1) == []
