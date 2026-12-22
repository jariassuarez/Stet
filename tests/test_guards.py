import pytest

from stet.guards import _NUMBER_RE, _dominant_latin_language, check_paragraph_guards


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


def test_guards_cjk_glossary_enforced_without_word_boundaries():
    orig = ["他悟出了天道的奥秘，随后踏上了漫长的旅途。"]
    bad = ["He grasped the secret of the sky path and set out on a long journey."]
    good = ["He grasped the secret of the Heavenly Dao and set out on a long journey."]
    glossary = {"天道": "Heavenly Dao"}

    feedback = check_paragraph_guards(orig, bad, intensity="balanced", glossary=glossary)
    assert feedback is not None
    assert "Heavenly Dao" in feedback
    assert check_paragraph_guards(orig, good, intensity="balanced", glossary=glossary) is None


def test_guards_cross_language_latin_non_english_and_unlisted_languages():
    # Spanish -> French
    es = ["Fue una noche oscura y tormentosa en 1924, pero el viento aullaba entre los árboles."]
    fr = ["C'était une nuit sombre et orageuse en 1924, mais le vent hurlait dans les arbres."]
    assert check_paragraph_guards(es, fr, intensity="light") is None

    # English -> Dutch
    en = ["It was a dark and stormy night in 1924, and the wind howled through the trees."]
    nl = ["Het was een donkere en stormachtige nacht in 1924, en de wind huilde door de bomen."]
    assert check_paragraph_guards(en, nl, intensity="light") is None


def test_guards_decimal_number_normalization_and_mass_blanking():
    # 1.5 must NOT match 15
    feedback = check_paragraph_guards(["She drank 1.5 liters of water."], ["She drank 15 liters of water."])
    assert feedback is not None
    assert "1.5" in feedback

    # 1.50 matches 1.5
    assert check_paragraph_guards(["She drank 1.50 liters of water."], ["She drank 1.5 liters of water."]) is None

    # Mass blanking of a multi-paragraph chapter must be rejected
    orig = ["Paragraph one.", "Paragraph two.", "Paragraph three.", "Paragraph four."]
    blanked = ["", "", "", "Paragraph four."]
    mass_fb = check_paragraph_guards(orig, blanked)
    assert mass_fb is not None
    assert "blanked" in mass_fb.lower()


def test_number_regex_detects_unicode_adjacent_and_suffixed_numbers():
    assert _NUMBER_RE.findall("第3章有500个金币") == ["3", "500"]
    assert _NUMBER_RE.findall("He finished 3rd in the 20th race over 5km.") == ["3", "20", "5"]
    # A single numeric token must stay intact.
    assert _NUMBER_RE.findall("It cost 3.5, 1,000 and 12 units.") == ["3.5", "1,000", "12"]

    # Dropping CJK-adjacent numbers must be rejected.
    feedback = check_paragraph_guards(
        ["第3章有500个金币，他在3rd层遇到了20th守卫，并跑了5km。"],
        ["本章金币很多，他在层遇到了守卫，并跑了很远。"],
        intensity="balanced",
    )
    assert feedback is not None
    assert "number" in feedback.lower()


def test_guards_preserve_three_decimal_floats():
    # 0.125 must NOT match 125
    feedback = check_paragraph_guards(["The dose was 0.125 mg."], ["The dose was 125 mg."])
    assert feedback is not None
    assert "0.125" in feedback

    # 0.500 and 0.5 are the same value
    assert check_paragraph_guards(["The dose was 0.500 mg."], ["The dose was 0.5 mg."]) is None

    # 3.142 must NOT match 3142
    feedback = check_paragraph_guards(["Pi is about 3.142."], ["Pi is about 3142."])
    assert feedback is not None
    assert "3.142" in feedback

    # Localized thousands ending in .000 must still equal comma-grouped thousands.
    assert check_paragraph_guards(["He paid 1,000 coins."], ["He paid 1.000 coins."]) is None


def test_guards_reject_same_script_heavy_rewrite():
    orig = ["Она медленно шла по длинному мраморному коридору, слушая тихое эхо своих шагов."]
    heavy = ["Гроза бушевала над спящим городом, и древние дубы стонали под натиском ветра."]
    feedback = check_paragraph_guards(orig, heavy, intensity="light")
    assert feedback is not None
    assert "similarity" in feedback.lower()

    # A light-touch edit within the same script still passes.
    light = ["Она медленно шла по длинному мраморному коридору, слушая тихое эхо шагов."]
    assert check_paragraph_guards(orig, light, intensity="light") is None


def test_dominant_latin_language_returns_none_when_top_score_tied():
    # Spanish and Portuguese share these stopwords, so the score is tied and the language is uncertain.
    assert _dominant_latin_language("que para por entre") is None
    assert _dominant_latin_language("the and") == "en"
    # A single strong stopword still identifies the language in a short input.
    assert _dominant_latin_language("the") == "en"


def test_guards_glossary_digit_term_adjacent_to_cjk():
    orig = ["这是3号房间，他走了进去。"]
    glossary = {"3号": "Room 3"}
    feedback = check_paragraph_guards(
        orig,
        ["This is chamber 3, he walked in."],
        intensity="balanced",
        glossary=glossary,
    )
    assert feedback is not None
    assert "Room 3" in feedback
    assert (
        check_paragraph_guards(
            orig,
            ["This is Room 3, he walked in."],
            intensity="balanced",
            glossary=glossary,
        )
        is None
    )


@pytest.mark.parametrize(
    "orig,new", [("It was -5°C.", "Il faisait 5°C."), ("5 men and 5 dogs", "5 hommes et 7 chiens")]
)
def test_changed_numbers_rejected(orig, new):
    assert check_paragraph_guards([orig], [new]) is not None


@pytest.mark.parametrize(
    "orig,new",
    [
        ("He paid 1,234 coins.", "Pagó 1.234 monedas."),
        ("He paid 1,234 coins.", "Il a payé 1 234 pièces."),
        ("Precision: 3.142", "Précision : 3,142"),
    ],
)
def test_localized_numbers_accepted(orig, new):
    assert check_paragraph_guards([orig], [new]) is None


def test_translation_allows_unchanged_web_addresses_but_still_checks_prose():
    url = "https://example.org/books/some-title"
    original = f"Read the book at ⟦1:{url}⟧."
    translated = f"Lisez le livre sur ⟦1:{url}⟧."
    options = {"mode": "translation", "source_language": "en", "target_language": "French"}
    assert check_paragraph_guards([original, url], [translated, url], **options) is None
    assert "untranslated" in check_paragraph_guards([original], [original], **options)
