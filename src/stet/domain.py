"""Core domain models for EPUB book correction."""


class Chapter:
    """Represents a single chapter extracted from an EPUB."""

    def __init__(self, paragraphs: list[str], source_path: str = "") -> None:
        self.paragraphs: list[str] = [p for p in paragraphs if p]
        self.corrected: list[str] = []
        self.proposed_names: dict[str, str] = {}
        self.source_path: str = source_path
        self.title: str = ""
        self.source_language: str = ""


class Book:
    """Represents an EPUB book composed of chapters."""

    def __init__(self) -> None:
        self.chapters: list[Chapter] = []
        self.source_epub: str = ""
