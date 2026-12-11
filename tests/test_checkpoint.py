import json
import threading
from pathlib import Path

import pytest

from stet.checkpoint import CheckpointStore, checkpoint_path, file_sha256
from stet.domain import Book, Chapter
from stet.pipeline import BookCorrectionPipeline, PipelineCancelledError
from stet.repository import EpubRepository


def test_checkpoint_store_roundtrip_and_hash_invalidation(tmp_path):
    cp_file = tmp_path / "book.epub.stet-checkpoint.json"
    store = CheckpointStore.load(cp_file, source_hash="abc123")
    store.record(0, ["Edited p1", "Edited p2"])
    store.record(1, [])

    reloaded = CheckpointStore.load(cp_file, source_hash="abc123")
    assert reloaded.chapters == {0: ["Edited p1", "Edited p2"], 1: []}

    mismatched = CheckpointStore.load(cp_file, source_hash="different-hash")
    assert mismatched.chapters == {}

    reloaded.clear()
    assert not cp_file.exists()


def test_pipeline_resumes_from_checkpoint_after_cancellation(tmp_path, mocker, minimal_epub_path):
    book = Book()
    book.source_epub = minimal_epub_path
    book.chapters = [
        Chapter(["ch0 p1"], "OEBPS/chapter1.xhtml"),
        Chapter(["ch1 p1"], "OEBPS/chapter2.xhtml"),
    ]
    out_dir = str(tmp_path / "out")
    cancel = threading.Event()
    calls: list[str] = []

    mock_correction = mocker.MagicMock(spec=["correct", "correct_with_feedback"])

    def first_run_correct(chapter):
        calls.append(chapter.source_path)
        chapter.corrected = [f"Edited {p}" for p in chapter.paragraphs]
        if chapter.source_path == "OEBPS/chapter2.xhtml":
            cancel.set()

    mock_correction.correct.side_effect = first_run_correct
    mock_review = mocker.MagicMock(spec=["review", "check_fidelity"])
    mock_repo = mocker.MagicMock(spec=EpubRepository)
    expected_dest = tmp_path / "out" / "minimal.epub"
    mock_repo.output_path.return_value = expected_dest

    pipeline1 = BookCorrectionPipeline(
        correction_service=mock_correction,
        review_service=mock_review,
        repository=mock_repo,
        max_workers=1,
        opinion=False,
        fidelity=False,
        output_dir=out_dir,
        resume=True,
        cancel_event=cancel,
    )
    with pytest.raises(PipelineCancelledError):
        pipeline1.run(book)

    cp_file = checkpoint_path(expected_dest)
    assert cp_file.is_file()
    assert "OEBPS/chapter1.xhtml" in calls

    # Second run resumes and skips chapter 0
    calls.clear()

    def second_run_correct(chapter):
        calls.append(chapter.source_path)
        chapter.corrected = [f"Edited2 {p}" for p in chapter.paragraphs]

    mock_correction.correct.side_effect = second_run_correct
    pipeline2 = BookCorrectionPipeline(
        correction_service=mock_correction,
        review_service=mock_review,
        repository=mock_repo,
        max_workers=1,
        opinion=False,
        fidelity=False,
        output_dir=out_dir,
        resume=True,
    )
    pipeline2.run(book)

    assert calls == ["OEBPS/chapter2.xhtml"]
    assert book.chapters[0].corrected == ["Edited ch0 p1"]
    assert book.chapters[1].corrected == ["Edited2 ch1 p1"]
    assert not cp_file.exists()
    assert file_sha256(Path(minimal_epub_path))


def test_load_returns_empty_store_for_invalid_utf8(tmp_path):
    cp_file = tmp_path / "book.epub.stet-checkpoint.json"
    cp_file.write_bytes(b'{"source_sha256": "abc123", "chapters": {"0": ["\xff"]}}')

    store = CheckpointStore.load(cp_file, source_hash="abc123")

    assert store.chapters == {}


def test_load_skips_non_ascii_decimal_digit_keys(tmp_path):
    cp_file = tmp_path / "book.epub.stet-checkpoint.json"
    cp_file.write_text(
        json.dumps({"source_sha256": "abc123", "chapters": {"0": ["Edited"], "\u00b2": ["Invalid"]}}),
        encoding="utf-8",
    )

    store = CheckpointStore.load(cp_file, source_hash="abc123")

    assert store.chapters == {0: ["Edited"]}


def test_file_sha256_returns_empty_string_for_unreadable_file(tmp_path, mocker):
    target = tmp_path / "book.epub"
    target.write_bytes(b"content")
    mocker.patch.object(Path, "open", side_effect=PermissionError("denied"))

    assert file_sha256(target) == ""


def test_load_ignores_checkpoint_when_source_hash_is_empty(tmp_path):
    cp_file = tmp_path / "book.epub.stet-checkpoint.json"
    cp_file.write_text(
        json.dumps({"source_sha256": "", "chapters": {"0": ["Stale"]}}),
        encoding="utf-8",
    )

    store = CheckpointStore.load(cp_file, source_hash="")

    assert store.chapters == {}


def test_clear_selected_indices_preserves_other_chapters(tmp_path):
    cp_file = tmp_path / "book.epub.stet-checkpoint.json"
    store = CheckpointStore.load(cp_file, source_hash="abc123")
    store.record(0, ["keep"])
    store.record(1, ["drop"])

    store.clear([1])

    assert cp_file.is_file()
    assert CheckpointStore.load(cp_file, "abc123").chapters == {0: ["keep"]}

    store.clear([0])

    assert not cp_file.exists()
