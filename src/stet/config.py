"""Application configuration loaded from CLI, environment variables, and XDG config."""

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stet.chunking import DEFAULT_MAX_CHUNK_TOKENS
from stet.prompts import EditIntensity, validate_intensity, validate_language

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_API_KEY = "lm-studio"
DEFAULT_MODEL = "local"
DEFAULT_MAX_WORKERS = 4
DEFAULT_INPUT_PATH = "books"
DEFAULT_OUTPUT_PATH = "output"
DEFAULT_LANGUAGE = "English"
DEFAULT_INTENSITY: EditIntensity = "balanced"


@dataclass(frozen=True)
class ProviderPreset:
    """Built-in OpenAI-compatible provider endpoint preset."""

    name: str
    base_url: str
    default_api_key: str
    default_model: str
    description: str


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "lm-studio": ProviderPreset(
        "lm-studio", DEFAULT_BASE_URL, DEFAULT_API_KEY, DEFAULT_MODEL, "Local LM Studio server"
    ),
    "ollama": ProviderPreset(
        "ollama", "http://localhost:11434/v1", "ollama", "llama3.2", "Local Ollama OpenAI-compatible server"
    ),
    "vllm": ProviderPreset(
        "vllm", "http://localhost:8000/v1", "vllm", "default", "Local vLLM OpenAI-compatible server"
    ),
    "openai": ProviderPreset("openai", "https://api.openai.com/v1", "", "gpt-4.1-mini", "OpenAI Chat Completions API"),
    "openrouter": ProviderPreset(
        "openrouter", "https://openrouter.ai/api/v1", "", "openai/gpt-4.1-mini", "OpenRouter model gateway"
    ),
    "deepseek": ProviderPreset(
        "deepseek", "https://api.deepseek.com/v1", "", "deepseek-chat", "DeepSeek OpenAI-compatible API"
    ),
    "groq": ProviderPreset(
        "groq", "https://api.groq.com/openai/v1", "", "llama-3.3-70b-versatile", "Groq fast inference API"
    ),
}


def resolve_provider_preset(name: str) -> ProviderPreset:
    """Look up a built-in provider preset by name (case-insensitive)."""
    key = name.strip().lower()
    if key not in PROVIDER_PRESETS:
        allowed = ", ".join(sorted(PROVIDER_PRESETS))
        raise ValueError(f"Unknown provider preset {name!r}; expected one of: {allowed}")
    return PROVIDER_PRESETS[key]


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
    editor_temperature: float | None = None
    reviewer_temperature: float | None = None
    fidelity_temperature: float | None = None
    target_language: str = DEFAULT_LANGUAGE
    edit_intensity: EditIntensity = DEFAULT_INTENSITY
    opinion: bool = True
    fidelity: bool = True
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS
    style_guide: str = ""
    structured_output: bool = True
    manual_review: bool = False


def load_style_guide(path: Path) -> str:
    """Read custom style-guide instructions from a UTF-8 text or Markdown file."""
    if not path.is_file():
        raise ValueError(f"Style guide file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def config_dir() -> Path:
    """Return the XDG config directory for Stet (~/.config/stet by default)."""
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "stet"


def config_path() -> Path:
    """Return the path to Stet's persistent JSON configuration file."""
    return config_dir() / "config.json"


def load_stored_config(path: Path | None = None) -> dict[str, Any]:
    """Read Stet's persistent JSON configuration if present."""
    target = path if path is not None else config_path()
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in config file {target}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {target} must contain a JSON object")
    return raw


def save_config(data: dict[str, Any], path: Path | None = None) -> Path:
    """Atomically write Stet's configuration file with owner-only permissions on POSIX."""
    target = path if path is not None else config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(target.parent, 0o700)

    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        if os.name == "posix":
            os.chmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _validate_profile_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Profile name must not be empty")
    return cleaned


def _profiles_map(stored: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = stored.get("profiles")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("profiles in config must be a JSON object")
    result: dict[str, dict[str, Any]] = {}
    for key, val in raw.items():
        if isinstance(key, str) and isinstance(val, dict):
            result[key] = dict(val)
    return result


def list_profiles(path: Path | None = None) -> list[str]:
    """Return sorted names of saved configuration profiles."""
    stored = load_stored_config(path)
    return sorted(_profiles_map(stored))


def save_profile(name: str, profile_data: dict[str, Any], path: Path | None = None) -> Path:
    """Save or overwrite a named profile inside Stet's persistent config.json."""
    key = _validate_profile_name(name)
    stored = load_stored_config(path)
    profiles = _profiles_map(stored)
    cleaned = {k: v for k, v in profile_data.items() if k != "profiles"}
    profiles[key] = cleaned
    stored["profiles"] = profiles
    return save_config(stored, path)


def delete_profile(name: str, path: Path | None = None) -> bool:
    """Delete a named profile from config.json. Returns True if it existed."""
    key = _validate_profile_name(name)
    stored = load_stored_config(path)
    profiles = _profiles_map(stored)
    if key not in profiles:
        return False
    del profiles[key]
    stored["profiles"] = profiles
    save_config(stored, path)
    return True


def _env(key: str, fallback: str = "") -> str:
    """Get an environment variable with optional fallback."""
    return os.environ.get(key) or fallback


def _stored_str(stored: dict[str, Any], key: str) -> str:
    value = stored.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return ""


def parse_temperature(value: Any, label: str = "Temperature") -> float | None:
    """Validate and parse an optional model temperature in [0.0, 2.0]."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, bool):
        raise ValueError(f"{label} temperature must be a number between 0.0 and 2.0")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} temperature must be a number between 0.0 and 2.0") from exc
    if not math.isfinite(parsed) or not (0.0 <= parsed <= 2.0):
        raise ValueError(f"{label} temperature must be between 0.0 and 2.0")
    return parsed


def _resolve_temperature(
    cli_val: float | None,
    env_keys: tuple[str, ...],
    stored: dict[str, Any],
    stored_key: str,
    fallback: float | None,
    label: str,
) -> float | None:
    if cli_val is not None:
        return parse_temperature(cli_val, label)
    for key in env_keys:
        raw = os.environ.get(key)
        if raw is not None and raw.strip():
            return parse_temperature(raw, label)
    if stored_key in stored and stored[stored_key] is not None and stored[stored_key] != "":
        return parse_temperature(stored[stored_key], label)
    return fallback


def _resolve_bool(stored: dict[str, Any], key: str, default: bool) -> bool:
    value = stored.get(key)
    if isinstance(value, bool):
        return value
    return default


def load_config(
    *,
    editor: tuple[str | None, str | None, str | None] = (None, None, None),
    reviewer: tuple[str | None, str | None, str | None] = (None, None, None),
    fidelity: tuple[str | None, str | None, str | None] = (None, None, None),
    max_workers: int | None = None,
    editor_temperature: float | None = None,
    reviewer_temperature: float | None = None,
    fidelity_temperature: float | None = None,
    target_language: str | None = None,
    edit_intensity: str | None = None,
    max_chunk_tokens: int | None = None,
    style_guide: str | None = None,
    profile: str | None = None,
    preset: str | None = None,
    config_file: Path | None = None,
) -> Config:
    """Resolve CLI values, process environment variables, stored config, and role defaults."""
    base_stored = load_stored_config(config_file)
    resolved_profile = (profile or _env("STET_PROFILE")).strip()
    if resolved_profile:
        profiles = _profiles_map(base_stored)
        if resolved_profile not in profiles:
            raise ValueError(f"Unknown profile: {resolved_profile!r}")
        stored = {**base_stored, **profiles[resolved_profile]}
    else:
        stored = base_stored

    resolved_preset = resolve_provider_preset(preset) if preset else None

    editor_url = (
        editor[0]
        or (resolved_preset.base_url if resolved_preset is not None else "")
        or _env("EDITOR_BASE_URL")
        or _env("LLM_BASE_URL")
        or _stored_str(stored, "editor_base_url")
        or DEFAULT_BASE_URL
    )
    if resolved_preset is not None:
        editor_key = (
            editor[1]
            or _env("EDITOR_API_KEY")
            or _env("LLM_API_KEY")
            or resolved_preset.default_api_key
            or _stored_str(stored, "editor_api_key")
        )
    else:
        editor_key = (
            editor[1]
            or _env("EDITOR_API_KEY")
            or _env("LLM_API_KEY")
            or _stored_str(stored, "editor_api_key")
            or DEFAULT_API_KEY
        )
    editor_model = (
        editor[2]
        or _env("EDITOR_MODEL")
        or _env("LLM_MODEL")
        or (resolved_preset.default_model if resolved_preset is not None else "")
        or _stored_str(stored, "editor_model")
        or DEFAULT_MODEL
    )

    reviewer_url = reviewer[0] or _env("REVIEWER_BASE_URL") or _stored_str(stored, "reviewer_base_url") or editor_url
    reviewer_key = reviewer[1] or _env("REVIEWER_API_KEY") or _stored_str(stored, "reviewer_api_key") or editor_key
    reviewer_model = reviewer[2] or _env("REVIEWER_MODEL") or _stored_str(stored, "reviewer_model") or editor_model

    fidelity_url = fidelity[0] or _env("FIDELITY_BASE_URL") or _stored_str(stored, "fidelity_base_url") or reviewer_url
    fidelity_key = fidelity[1] or _env("FIDELITY_API_KEY") or _stored_str(stored, "fidelity_api_key") or reviewer_key
    fidelity_model = fidelity[2] or _env("FIDELITY_MODEL") or _stored_str(stored, "fidelity_model") or reviewer_model

    resolved_editor_temp = _resolve_temperature(
        editor_temperature,
        ("EDITOR_TEMPERATURE", "LLM_TEMPERATURE"),
        stored,
        "editor_temperature",
        None,
        "Editor",
    )
    resolved_reviewer_temp = _resolve_temperature(
        reviewer_temperature,
        ("REVIEWER_TEMPERATURE",),
        stored,
        "reviewer_temperature",
        resolved_editor_temp,
        "Reviewer",
    )
    resolved_fidelity_temp = _resolve_temperature(
        fidelity_temperature,
        ("FIDELITY_TEMPERATURE",),
        stored,
        "fidelity_temperature",
        resolved_reviewer_temp,
        "Fidelity",
    )

    if max_workers is None:
        env_workers = os.environ.get("MAX_WORKERS")
        if env_workers:
            try:
                max_workers = int(env_workers)
            except ValueError as exc:
                raise ValueError("MAX_WORKERS must be a positive integer") from exc
        elif "max_workers" in stored and stored["max_workers"] is not None:
            raw_workers = stored["max_workers"]
            if isinstance(raw_workers, bool) or not isinstance(raw_workers, int):
                raise ValueError("max_workers in config must be a positive integer")
            max_workers = raw_workers
        else:
            max_workers = DEFAULT_MAX_WORKERS
    if max_workers < 1:
        raise ValueError("Maximum workers must be at least 1")

    resolved_language = validate_language(
        target_language or _env("TARGET_LANGUAGE") or _stored_str(stored, "target_language") or DEFAULT_LANGUAGE
    )
    resolved_intensity = validate_intensity(
        edit_intensity or _env("EDIT_INTENSITY") or _stored_str(stored, "edit_intensity") or DEFAULT_INTENSITY
    )

    input_path = _env("INPUT_PATH") or _stored_str(stored, "input_path") or DEFAULT_INPUT_PATH
    output_path = _env("OUTPUT_PATH") or _stored_str(stored, "output_path") or DEFAULT_OUTPUT_PATH

    if max_chunk_tokens is None:
        env_chunk = os.environ.get("MAX_CHUNK_TOKENS")
        if env_chunk:
            try:
                max_chunk_tokens = int(env_chunk)
            except ValueError as exc:
                raise ValueError("MAX_CHUNK_TOKENS must be a non-negative integer") from exc
        elif "max_chunk_tokens" in stored and stored["max_chunk_tokens"] is not None:
            raw_chunk = stored["max_chunk_tokens"]
            if isinstance(raw_chunk, bool) or not isinstance(raw_chunk, int):
                raise ValueError("max_chunk_tokens in config must be a non-negative integer")
            max_chunk_tokens = raw_chunk
        else:
            max_chunk_tokens = DEFAULT_MAX_CHUNK_TOKENS
    if max_chunk_tokens < 0:
        raise ValueError("Maximum chunk tokens must be 0 or greater")

    resolved_style_guide = (
        style_guide.strip()
        if style_guide is not None and style_guide.strip()
        else _env("STYLE_GUIDE").strip() or _stored_str(stored, "style_guide")
    )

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
        input_path=input_path,
        output_path=output_path,
        editor_temperature=resolved_editor_temp,
        reviewer_temperature=resolved_reviewer_temp,
        fidelity_temperature=resolved_fidelity_temp,
        target_language=resolved_language,
        edit_intensity=resolved_intensity,
        opinion=_resolve_bool(stored, "opinion", True),
        fidelity=_resolve_bool(stored, "fidelity", True),
        max_chunk_tokens=max_chunk_tokens,
        style_guide=resolved_style_guide,
        structured_output=_resolve_bool(stored, "structured_output", True),
        manual_review=_resolve_bool(stored, "manual_review", False),
    )
