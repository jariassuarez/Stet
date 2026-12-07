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
