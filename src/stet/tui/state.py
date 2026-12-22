"""Session state and helpers for the Stet interactive console."""

from contextlib import suppress
from dataclasses import dataclass, field, replace
from itertools import islice
from pathlib import Path
from typing import Any

from stet.config import Config, load_stored_config, save_config
from stet.domain import Book
from stet.epub import EpubParser
from stet.glossary import (
    Glossary,
    LearnedGlossary,
    extract_glossary_candidates,
    glossary_path,
    load_glossary,
    save_glossary,
)
from stet.pipeline import style_review_enabled
from stet.prompts import EditIntensity, Mode
from stet.utils import discover_epubs, select_chapters

__all__ = ["SessionState", "discover_epubs", "inspect_epub", "mask_secret"]


def mask_secret(secret: str) -> str:
    """Return a masked representation of an API key safe for display."""
    cleaned = secret.strip()
    if not cleaned:
        return "(unset)"
    if len(cleaned) <= 6:
        return "••••"
    return f"{cleaned[:2]}••••{cleaned[-4:]}"


def inspect_epub(path: Path) -> tuple[int, list[str]]:
    """Parse an EPUB and return its chapter count and chapter archive paths."""
    book = _inspect_book(path)
    return len(book.chapters), [chapter.source_path for chapter in book.chapters]


def _inspect_book(path: Path) -> Book:
    if not path.is_file() or path.suffix.lower() != ".epub":
        raise ValueError(f"Not an EPUB file: {path}")
    book = EpubParser().parse(str(path))
    if not book.chapters:
        raise ValueError(f"No editable HTML chapters in {path}")
    return book


@dataclass
class SessionState:
    """Mutable session configuration for the interactive console."""

    editor_base_url: str
    editor_api_key: str
    editor_model: str
    editor_temperature: float | None
    reviewer_inherit: bool
    reviewer_base_url: str
    reviewer_api_key: str
    reviewer_model: str
    reviewer_temperature: float | None
    fidelity_inherit: bool
    fidelity_base_url: str
    fidelity_api_key: str
    fidelity_model: str
    fidelity_temperature: float | None
    target_language: str
    edit_intensity: EditIntensity
    max_workers: int
    opinion: bool
    fidelity: bool
    books_dir: str
    output_dir: str
    max_chunk_tokens: int = 3000
    book_path: Path | None = None
    chapter_count: int = 0
    chapter_paths: list[str] = field(default_factory=list)
    chapter_titles: list[str] = field(default_factory=list)
    excluded: tuple[int, ...] = ()
    initial: int = 0
    final: int = 0
    no_copy: bool = False
    glossary: dict[str, str] = field(default_factory=dict)
    glossary_candidates: tuple[str, ...] = ()
    style_guide: str = ""
    structured_output: bool = True
    manual_review: bool = False
    bilingual: bool = False
    update_language: bool = False
    resume: bool = True
    mode: Mode = "correction"

    def snapshot(self) -> "SessionState":
        """Return an isolated copy safe for read-only use by background worker threads."""
        return replace(
            self,
            chapter_paths=list(self.chapter_paths),
            chapter_titles=list(self.chapter_titles),
            glossary=dict(self.glossary),
        )

    @classmethod
    def from_config(
        cls,
        config: Config,
        *,
        input_path: Path | None = None,
        output_dir: Path | None = None,
        initial: int = 0,
        final: int = 0,
        opinion: bool | None = None,
        fidelity: bool | None = None,
        no_copy: bool = False,
        structured_output: bool | None = None,
        glossary: dict[str, str] | None = None,
        bilingual: bool = False,
        update_language: bool = False,
        resume: bool = True,
        excluded: tuple[int, ...] = (),
    ) -> "SessionState":
        """Create a SessionState from a resolved Config and optional CLI overrides."""
        reviewer_inherit = (
            config.reviewer_base_url == config.editor_base_url
            and config.reviewer_api_key == config.editor_api_key
            and config.reviewer_model == config.editor_model
            and config.reviewer_temperature == config.editor_temperature
        )
        fidelity_inherit = (
            config.fidelity_base_url == config.reviewer_base_url
            and config.fidelity_api_key == config.reviewer_api_key
            and config.fidelity_model == config.reviewer_model
            and config.fidelity_temperature == config.reviewer_temperature
        )
        state = cls(
            editor_base_url=config.editor_base_url,
            editor_api_key=config.editor_api_key,
            editor_model=config.editor_model,
            editor_temperature=config.editor_temperature,
            reviewer_inherit=reviewer_inherit,
            reviewer_base_url=config.reviewer_base_url,
            reviewer_api_key=config.reviewer_api_key,
            reviewer_model=config.reviewer_model,
            reviewer_temperature=config.reviewer_temperature,
            fidelity_inherit=fidelity_inherit,
            fidelity_base_url=config.fidelity_base_url,
            fidelity_api_key=config.fidelity_api_key,
            fidelity_model=config.fidelity_model,
            fidelity_temperature=config.fidelity_temperature,
            mode=config.mode,
            target_language=config.target_language,
            edit_intensity=config.edit_intensity,
            max_workers=config.default_max_workers,
            opinion=config.opinion if opinion is None else opinion,
            fidelity=config.fidelity if fidelity is None else fidelity,
            books_dir=str(input_path) if input_path and input_path.is_dir() else config.input_path,
            output_dir=str(output_dir) if output_dir is not None else config.output_path,
            max_chunk_tokens=config.max_chunk_tokens,
            style_guide=config.style_guide,
            structured_output=config.structured_output if structured_output is None else structured_output,
            manual_review=config.manual_review,
            bilingual=bilingual,
            update_language=update_language,
            resume=resume,
            initial=initial,
            final=final,
            no_copy=no_copy,
        )

        candidate = input_path if input_path is not None else Path(config.input_path)
        if candidate.is_file() and candidate.suffix.lower() == ".epub":
            with suppress(Exception):
                state.select_book(candidate)
        elif candidate.is_dir():
            epubs = discover_epubs(candidate)
            if len(epubs) == 1:
                with suppress(Exception):
                    state.select_book(epubs[0])
        if glossary is not None:
            state.glossary = dict(glossary)
        if excluded:
            select_chapters(state.chapter_count, state.initial, state.final, excluded)
            state.excluded = excluded
        return state

    def select_book(self, path: Path) -> None:
        """Select an EPUB file and populate its chapter metadata."""
        book = _inspect_book(path)
        count = len(book.chapters)
        if self.book_path != path:
            self.excluded = ()
        self.book_path = path
        self.chapter_count = count
        self.chapter_paths = [chapter.source_path for chapter in book.chapters]
        self.chapter_titles = [chapter.title or Path(chapter.source_path).name for chapter in book.chapters]
        if self.initial > count:
            self.initial = 0
        if self.final > count or (self.final and self.final < self.initial):
            self.final = 0
        # Sample the already parsed book so an empty glossary can show suggestions without a model call.
        sample = islice((p for chapter in book.chapters for p in chapter.paragraphs), 250)
        self.glossary_candidates = tuple(extract_glossary_candidates(list(sample), min_count=2, limit=25))
        self.glossary = {}
        with suppress(Exception):
            self.glossary = load_glossary(glossary_path(path)).entries

    def learned_glossary(self) -> LearnedGlossary | None:
        """Load the selected scope without mixing discoveries into manual overrides."""
        if self.book_path is None:
            return None
        return LearnedGlossary(self.book_path, self.mode, self.target_language, self.glossary)

    def save_book_glossary(self) -> Path | None:
        """Persist the current glossary for the selected book."""
        if self.book_path is None:
            return None
        return save_glossary(Glossary(entries=dict(self.glossary)), glossary_path(self.book_path))

    @property
    def style_review(self) -> bool:
        return style_review_enabled(self.mode, self.opinion)

    def effective_reviewer(self) -> tuple[str, str, str, float | None]:
        """Return resolved (base_url, api_key, model, temperature) for the reviewer."""
        if self.reviewer_inherit:
            return (
                self.editor_base_url,
                self.editor_api_key,
                self.editor_model,
                self.editor_temperature,
            )
        return (
            self.reviewer_base_url,
            self.reviewer_api_key,
            self.reviewer_model,
            self.reviewer_temperature,
        )

    def effective_fidelity(self) -> tuple[str, str, str, float | None]:
        """Return resolved (base_url, api_key, model, temperature) for the fidelity check."""
        if self.fidelity_inherit:
            return self.effective_reviewer()
        return (
            self.fidelity_base_url,
            self.fidelity_api_key,
            self.fidelity_model,
            self.fidelity_temperature,
        )

    def to_stored_dict(self) -> dict[str, Any]:
        """Serialize persistent user settings for ~/.config/stet/config.json."""
        data: dict[str, Any] = {
            "editor_base_url": self.editor_base_url,
            "editor_api_key": self.editor_api_key,
            "editor_model": self.editor_model,
            "editor_temperature": self.editor_temperature,
            "mode": self.mode,
            "target_language": self.target_language,
            "edit_intensity": self.edit_intensity,
            "max_workers": self.max_workers,
            "opinion": self.opinion,
            "fidelity": self.fidelity,
            "input_path": self.books_dir,
            "output_path": self.output_dir,
            "max_chunk_tokens": self.max_chunk_tokens,
            "structured_output": self.structured_output,
            "manual_review": self.manual_review,
        }
        if self.style_guide.strip():
            data["style_guide"] = self.style_guide.strip()
        if not self.reviewer_inherit:
            data["reviewer_base_url"] = self.reviewer_base_url
            data["reviewer_api_key"] = self.reviewer_api_key
            data["reviewer_model"] = self.reviewer_model
            data["reviewer_temperature"] = self.reviewer_temperature
        if not self.fidelity_inherit:
            data["fidelity_base_url"] = self.fidelity_base_url
            data["fidelity_api_key"] = self.fidelity_api_key
            data["fidelity_model"] = self.fidelity_model
            data["fidelity_temperature"] = self.fidelity_temperature
        return data

    def save(self) -> Path:
        """Persist current settings to ~/.config/stet/config.json, preserving saved profiles."""
        data = self.to_stored_dict()
        existing = load_stored_config()
        if isinstance(existing.get("profiles"), dict):
            data["profiles"] = existing["profiles"]
        return save_config(data)
