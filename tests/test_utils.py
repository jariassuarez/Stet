from stet.utils import batch_paragraphs, estimate_tokens, natural_sort_key


def test_natural_sort_key_numeric():
    assert natural_sort_key("chapter10") == ["chapter", 10, ""]
    assert natural_sort_key("chapter2") == ["chapter", 2, ""]


def test_natural_sort_key_case_insensitive():
    assert natural_sort_key("ABC") == ["abc"]
    assert natural_sort_key("abc") == ["abc"]


def test_natural_sort_key_sorting():
    files = ["chapter10.xhtml", "chapter1.xhtml", "chapter2.xhtml"]
    sorted_files = sorted(files, key=natural_sort_key)
    assert sorted_files == ["chapter1.xhtml", "chapter2.xhtml", "chapter10.xhtml"]


def test_estimate_tokens():
    assert estimate_tokens("") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 40) == 10
    assert estimate_tokens("a" * 39) == 9


def test_batch_paragraphs_empty():
    assert batch_paragraphs([], max_tokens=100) == []


def test_batch_paragraphs_single():
    paragraphs = ["short text"]
    batches = batch_paragraphs(paragraphs, max_tokens=100)
    assert batches == ["short text"]


def test_batch_paragraphs_splits_correctly():
    # Each paragraph is ~10 chars -> ~2 tokens
    paragraphs = ["paragraph1", "paragraph2", "paragraph3"]
    batches = batch_paragraphs(paragraphs, max_tokens=5)
    # 2 paragraphs = 4 tokens + 1 for \n\n = 5 tokens which exactly fits max_tokens=5
    # So first two group together, third is alone
    assert len(batches) == 2
    assert batches[0] == "paragraph1\n\nparagraph2"
    assert batches[1] == "paragraph3"


def test_batch_paragraphs_groups_when_fitting():
    # Very small paragraphs, should group
    paragraphs = ["a", "b", "c"]
    batches = batch_paragraphs(paragraphs, max_tokens=100)
    assert batches == ["a\n\nb\n\nc"]


def test_batch_paragraphs_oversized_paragraph():
    """A paragraph exceeding max_tokens alone should still be placed in its own batch."""
    paragraphs = ["x" * 1000]
    batches = batch_paragraphs(paragraphs, max_tokens=10)
    assert len(batches) == 1
    assert batches[0] == "x" * 1000
