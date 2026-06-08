"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass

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
    return os.environ.get(key, fallback)


def load_config() -> Config:
    """Load configuration from environment variables and .env file."""
    load_dotenv()

    # Editor uses explicit editor vars, falling back to legacy LLM_* vars
    editor_url = _env("EDITOR_BASE_URL") or _env("LLM_BASE_URL", "http://localhost:1234/v1")
    editor_key = _env("EDITOR_API_KEY") or _env("LLM_API_KEY", "lm-studio")
    editor_model = _env("EDITOR_MODEL") or _env("LLM_MODEL", "local")

    # Reviewer falls back to editor settings
    reviewer_url = _env("REVIEWER_BASE_URL") or editor_url
    reviewer_key = _env("REVIEWER_API_KEY") or editor_key
    reviewer_model = _env("REVIEWER_MODEL") or editor_model

    # Fidelity falls back to reviewer settings
    fidelity_url = _env("FIDELITY_BASE_URL") or reviewer_url
    fidelity_key = _env("FIDELITY_API_KEY") or reviewer_key
    fidelity_model = _env("FIDELITY_MODEL") or reviewer_model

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
        default_max_workers=int(_env("MAX_WORKERS", "4")),
        input_path=_env("INPUT_PATH", "books"),
        output_path=_env("OUTPUT_PATH", "output"),
    )
