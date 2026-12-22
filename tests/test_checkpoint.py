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


def test_checkpoint_requires_matching_edit_settings(tmp_path):
    cp_file = tmp_path / "book.epub.stet-checkpoint.json"
    previous = CheckpointStore.load(cp_file, "book", settings_hash="english-glossary-v1")
    previous.record(0, ["Edited"])
    assert CheckpointStore.load(cp_file, "book", settings_hash="english-glossary-v1").chapters == {0: ["Edited"]}
    assert CheckpointStore.load(cp_file, "book", settings_hash="spanish-glossary-v2").chapters == {}
    assert CheckpointStore.load(cp_file, "book").chapters == {}


@pytest.mark.integration
def test_manual_review_resumes_pending_without_reediting(tmp_path, mocker, minimal_epub_path):
    from stet.epub import EpubParser

    path = tmp_path / "minimal.epub.stet-review.json"
    source_hash = file_sha256(Path(minimal_epub_path))
    repository = EpubRepository()
    correction = mocker.Mock()
    calls = []

    def edit(chapter):
        calls.append(chapter.source_path)
        chapter.corrected = [f"Edited {p}" for p in chapter.paragraphs]

    correction.correct.side_effect = edit
    first = EpubParser().parse(minimal_epub_path)
    store = CheckpointStore.load(path, source_hash, settings_hash="same-session")

    def commit_then_cancel(indices):
        if indices == [1]:
            return False
        assert indices == [0]
        paragraphs = ["Human wording", *first.chapters[0].paragraphs[1:]]
        store.record_decisions({0: paragraphs})
        return True

    def pipeline(checkpoint, wait):
        return BookCorrectionPipeline(
            correction,
            mocker.Mock(),
            repository,
            max_workers=1,
            opinion=False,
            fidelity=False,
            defer_save=True,
            review_checkpoint=checkpoint,
            on_batch_wait=wait,
        )

    with pytest.raises(PipelineCancelledError):
        pipeline(store, commit_then_cancel).run(first)
    assert len(calls) == 2

    resumed = CheckpointStore.load(path, source_hash, settings_hash="same-session")
    reopened = EpubParser().parse(minimal_epub_path)

    def verify_pending(indices):
        assert indices == [1]
        assert reopened.chapters[0].corrected[0] == "Human wording"
        return True

    second_pipeline = pipeline(resumed, verify_pending)
    second_pipeline.run(reopened)
    assert len(calls) == 2
    assert second_pipeline.chapter_reviews[1].edited[0].startswith("Edited ")


def test_checkpoint_ignores_invalid_xml_in_saved_results(tmp_path):
    path = tmp_path / "checkpoint.json"
    store = CheckpointStore(path, "abc")
    store.record(0, ["valid"])
    store.record(1, ["bad\x00text"])
    assert CheckpointStore.load(path, "abc").chapters == {0: ["valid"]}


def test_interrupted_translation_retries_fallback_but_reuses_accepted_chapters(tmp_path, mocker, minimal_epub_path):
    book = Book()
    book.source_epub = minimal_epub_path
    book.chapters = [Chapter(["First sentence."]), Chapter(["Second sentence."]), Chapter([])]
    dest = tmp_path / "out" / "book.epub"
    repo = mocker.Mock(spec=EpubRepository)
    repo.output_path.return_value = dest
    store = CheckpointStore(checkpoint_path(dest), file_sha256(Path(minimal_epub_path)))
    store.record(0, ["Première phrase."])
    store.record(1, [])
    store.record(2, [])
    editor = mocker.Mock()
    editor.correct.side_effect = lambda ch: setattr(ch, "corrected", ["Deuxième phrase."])
    pipeline = BookCorrectionPipeline(
        editor,
        mocker.Mock(),
        repo,
        mode="translation",
        target_language="French",
        opinion=False,
        fidelity=False,
        resume=True,
    )
    pipeline.run(book)
    editor.correct.assert_called_once_with(book.chapters[1])
    assert book.chapters[0].corrected == ["Première phrase."]
    assert book.chapters[1].corrected == ["Deuxième phrase."]
    assert pipeline.last_report.skipped_count == 1
