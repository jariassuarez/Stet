import json
import os
import stat
from pathlib import Path

from stet.glossary import Glossary, save_glossary
from stet.utils import (
    atomic_write_text,
    batch_paragraphs,
    discover_epubs,
    estimate_tokens,
    natural_sort_key,
)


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


def test_discover_epubs_returns_empty_when_directory_cannot_be_listed(monkeypatch, tmp_path):
    def raise_permission_error(self):
        raise PermissionError("directory is not readable")

    monkeypatch.setattr(Path, "iterdir", raise_permission_error)
    assert discover_epubs(tmp_path) == []


def test_atomic_write_text_preserves_existing_parent_permissions(tmp_path):
    parent = tmp_path / "shared"
    parent.mkdir()
    if os.name == "posix":
        os.chmod(parent, 0o755)
    target = parent / "glossary.json"

    atomic_write_text(target, "{}\n", owner_only=True)

    assert target.read_text(encoding="utf-8") == "{}\n"
    if os.name == "posix":
        assert stat.S_IMODE(parent.stat().st_mode) == 0o755
        assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_save_glossary_works_when_shared_parent_cannot_be_chmodded(tmp_path, monkeypatch):
    parent = tmp_path / "shared"
    parent.mkdir()
    if os.name == "posix":
        os.chmod(parent, 0o755)
    real_chmod = os.chmod

    def guarded_chmod(target, mode, *args, **kwargs):
        if isinstance(target, (str, os.PathLike)) and Path(target) == parent:
            raise PermissionError(f"cannot change permissions of {target}")
        return real_chmod(target, mode, *args, **kwargs)

    monkeypatch.setattr("stet.utils.os.chmod", guarded_chmod)
    saved = save_glossary(Glossary(entries={"Aria": "Aria"}), parent / "glossary.json")

    assert json.loads(saved.read_text(encoding="utf-8")) == {"Aria": "Aria"}
    if os.name == "posix":
        assert stat.S_IMODE(parent.stat().st_mode) == 0o755
