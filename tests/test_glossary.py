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


def test_learn_names_requires_aligned_evidence_and_respects_manual_entries(tmp_path, monkeypatch):
    from stet.glossary import LearnedGlossary

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    book = tmp_path / "Book.epub"
    names = LearnedGlossary(book, "translation", "French", {"Lena": "Léna"})
    source = ["Lena and Mira walked through Black Forest.", "They came back to New York."]
    edited = ["Lena et Mira traversaient la Forêt-Noire.", "Elles sont revenues à New York."]
    proposed = {
        "Lena": "Lena",
        "Mira": "Mira",
        "Black Forest": "Forêt-Noire",
        "They": "Mira",
        "Ghost": "Mira",
        "New York": "Londres",
        "Mir": "Mira",
        "Lena\nextra": "Lena",
    }
    names.learn(source, edited, proposed)
    assert names.entries == {"Mira": "Mira", "Black Forest": "Forêt-Noire"}
    assert names.relevant("Mira left.") == {"Mira": "Mira"}
    assert names.relevant("Miranda left.") == {}
    names.learn(["Mira."], ["Myra."], {"Mira": "Myra"})
    assert LearnedGlossary(book, "translation", "french").entries == names.entries
    assert LearnedGlossary(book, "correction", "French").entries == {}
    assert LearnedGlossary(book, "translation", "Spanish").entries == {}
    assert LearnedGlossary(tmp_path / "other.epub", "translation", "French").entries == {}
    assert LearnedGlossary(book, "translation", "French", {"MIRA": "Mirabelle"}).relevant("Mira") == {}


def test_learn_correction_preserves_names_and_rejects_mixed_spellings(tmp_path, monkeypatch):
    from stet.glossary import LearnedGlossary

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    names = LearnedGlossary(tmp_path / "Book.epub", "correction", "English")
    names.learn(
        ["Mira met Lily in York.", "Mira left."],
        ["Mira met Lily in York.", "Myra left."],
        {"Lily": "Lily", "Mira": "Mira", "York": "Lily"},
    )
    assert names.entries == {"Lily": "Lily"}


def test_auto_glossary_discards_pronouns_and_lowercase_nouns_but_accepts_uncased_scripts(tmp_path, monkeypatch):
    from stet.glossary import LearnedGlossary

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    names = LearnedGlossary(tmp_path / "Book.epub", "translation", "French")
    names.learn(
        ["She made tea at home.", "東京へ。"],
        ["Elle fit du thé chez elle.", "À Tokyo."],
        {"She": "Elle", "tea": "thé", "東京": "Tokyo"},
    )
    assert names.entries == {"東京": "Tokyo"}


def test_auto_glossary_never_maps_two_distinct_characters_to_each_other(tmp_path, monkeypatch):
    from stet.glossary import LearnedGlossary

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    names = LearnedGlossary(tmp_path / "Book.epub", "translation", "French")
    names.learn(["Mira saw Clara."], ["Mira vit Clara."], {"Mira": "Clara", "Clara": "Mira"})
    assert names.entries == {}


def test_learned_french_place_ignores_contextual_article_in_existing_and_new_entries(tmp_path, monkeypatch):
    from stet.glossary import LearnedGlossary
    from stet.guards import check_paragraph_guards

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path = tmp_path / "book.epub"
    names = LearnedGlossary(path, "translation", "French")
    save_glossary(Glossary({"Royal Palace": "au Palais Royal", "Le Havre": "Le Havre"}), names.path)
    names = LearnedGlossary(path, "translation", "French")
    names.learn(
        ["They arrived at Stone Bridge."],
        ["Ils sont arrivés au Pont de Pierre."],
        {"Stone Bridge": "au Pont de Pierre"},
    )
    assert names.entries == {"Royal Palace": "Palais Royal", "Le Havre": "Le Havre", "Stone Bridge": "Pont de Pierre"}
    source = ["They walked out of the Royal Palace."]
    target = ["Ils sont sortis du Palais Royal."]
    assert (
        check_paragraph_guards(source, target, mode="translation", target_language="French", glossary=names.entries)
        is None
    )
    assert check_paragraph_guards(
        source, ["Ils sont sortis du Château."], mode="translation", target_language="French", glossary=names.entries
    )
    assert check_paragraph_guards(
        source, target, mode="translation", target_language="French", glossary={"Royal Palace": "au Palais Royal"}
    )
