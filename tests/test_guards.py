from stet.guards import check_paragraph_guards


def test_guards_accept_clean_light_edit():
    orig = ["It was a dark and stormy night in 1924, and the wind howled through the trees."]
    edited = ["It was a dark, stormy night in 1924, and the wind howled through the trees."]
    assert check_paragraph_guards(orig, edited, intensity="light") is None


def test_guards_reject_heavy_rewrite_in_light_mode():
    orig = ["It was a dark and stormy night in 1924, and the wind howled through the trees."]
    edited = ["Lightning tore across the midnight sky while ancient oaks groaned under the tempest."]
    feedback = check_paragraph_guards(orig, edited, intensity="light")
    assert feedback is not None
    assert "Paragraph 0" in feedback


def test_guards_reject_dropped_numbers():
    orig = ["The expedition departed on May 14, 1892 with 42 horses and 7 wagons."]
    edited = ["The expedition departed in May with many horses and several wagons."]
    feedback = check_paragraph_guards(orig, edited, intensity="balanced")
    assert feedback is not None
    assert "Paragraph 0" in feedback
    assert "number" in feedback.lower()


def test_guards_reject_massive_truncation():
    orig = [
        "She walked slowly down the long marble corridor, listening to the faint echo of her boots "
        "and watching the candlelight flicker against the tapestries."
    ]
    edited = ["She walked down the corridor."]
    feedback = check_paragraph_guards(orig, edited, intensity="balanced")
    assert feedback is not None
    assert "Paragraph 0" in feedback


def test_guards_allow_empty_watermark_removal():
    orig = ["Translated by FreeWebNovels.com — read more at our site!"]
    edited = [""]
    assert check_paragraph_guards(orig, edited, intensity="light") is None


def test_guards_enforce_glossary_terms():
    orig = ["Lord Kurogane drew the Muramasa blade before the Imperial Court."]
    edited = ["Lord Blacksteel drew the Muramasa blade before the Imperial Court."]
    feedback = check_paragraph_guards(orig, edited, intensity="balanced", glossary={"Kurogane": "Kurogane"})
    assert feedback is not None
    assert "Kurogane" in feedback


def test_guards_accept_localized_numbers_word_boundary_glossary_and_latin_translation():
    # Localized number formatting (1,000 -> 1.000, 3.5 -> 3,5)
    assert (
        check_paragraph_guards(["He paid 1,000 coins and 3.5 silver."], ["He paid 1.000 coins and 3,5 silver."]) is None
    )

    # Glossary term "Art" must not false-positive on "started"
    assert (
        check_paragraph_guards(
            ["He started walking down the quiet road at dusk."],
            ["He started walking down the quiet road at dusk."],
            glossary={"Art": "Arte"},
        )
        is None
    )

    # Cross-language English -> Spanish translation should not trip Latin similarity floor
    en = ["It was a dark and stormy night in 1924, and the wind howled through the trees."]
    es = ["Fue una noche oscura y tormentosa en 1924, y el viento aullaba entre los árboles."]
    assert check_paragraph_guards(en, es, intensity="light") is None
