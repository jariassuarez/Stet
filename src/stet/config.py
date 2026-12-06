"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    """Application settings."""

    editor_base_url: str
    editor_api_key: str
    editor_model: str
    reviewer_base_url: str
    reviewer_api_key: str
    reviewer_model: str
    fidelity_base_url: str
    fidelity_api_key: str
    fidelity_model: str
    default_max_workers: int
    input_path: str
    output_path: str


def _env(key: str, fallback: str = "") -> str:
    """Get an environment variable with optional fallback."""
    return os.environ.get(key) or fallback


def load_config(
    *,
    editor: tuple[str | None, str | None, str | None] = (None, None, None),
    reviewer: tuple[str | None, str | None, str | None] = (None, None, None),
    fidelity: tuple[str | None, str | None, str | None] = (None, None, None),
    max_workers: int | None = None,
) -> Config:
    """Resolve CLI values, environment variables, and role defaults."""
    load_dotenv(Path.cwd() / ".env")

    editor_url = editor[0] or _env("EDITOR_BASE_URL") or _env("LLM_BASE_URL", "http://localhost:1234/v1")
    editor_key = editor[1] or _env("EDITOR_API_KEY") or _env("LLM_API_KEY", "lm-studio")
    editor_model = editor[2] or _env("EDITOR_MODEL") or _env("LLM_MODEL", "local")

    reviewer_url = reviewer[0] or _env("REVIEWER_BASE_URL") or editor_url
    reviewer_key = reviewer[1] or _env("REVIEWER_API_KEY") or editor_key
    reviewer_model = reviewer[2] or _env("REVIEWER_MODEL") or editor_model

    fidelity_url = fidelity[0] or _env("FIDELITY_BASE_URL") or reviewer_url
    fidelity_key = fidelity[1] or _env("FIDELITY_API_KEY") or reviewer_key
    fidelity_model = fidelity[2] or _env("FIDELITY_MODEL") or reviewer_model

    if max_workers is None:
        try:
            max_workers = int(_env("MAX_WORKERS", "4"))
        except ValueError as exc:
            raise ValueError("MAX_WORKERS must be a positive integer") from exc
    if max_workers < 1:
        raise ValueError("Maximum workers must be at least 1")

    return Config(
        editor_base_url=editor_url,
        editor_api_key=editor_key,
        editor_model=editor_model,
        reviewer_base_url=reviewer_url,
        reviewer_api_key=reviewer_key,
        reviewer_model=reviewer_model,
        fidelity_base_url=fidelity_url,
        fidelity_api_key=fidelity_key,
        fidelity_model=fidelity_model,
        default_max_workers=max_workers,
        input_path=_env("INPUT_PATH", "books"),
        output_path=_env("OUTPUT_PATH", "output"),
    )
