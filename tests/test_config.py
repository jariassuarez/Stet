import json
import os
import stat

import pytest

from stet.config import Config, config_path, load_config, save_config


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """Isolate XDG config and remove relevant env vars before each test."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    for key in [
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LLM_TEMPERATURE",
        "EDITOR_BASE_URL",
        "EDITOR_API_KEY",
        "EDITOR_MODEL",
        "EDITOR_TEMPERATURE",
        "REVIEWER_BASE_URL",
        "REVIEWER_API_KEY",
        "REVIEWER_MODEL",
        "REVIEWER_TEMPERATURE",
        "FIDELITY_BASE_URL",
        "FIDELITY_API_KEY",
        "FIDELITY_MODEL",
        "FIDELITY_TEMPERATURE",
        "MAX_WORKERS",
        "INPUT_PATH",
        "OUTPUT_PATH",
        "TARGET_LANGUAGE",
        "EDIT_INTENSITY",
    ]:
        monkeypatch.delenv(key, raising=False)


def test_load_config_defaults():
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.editor_base_url == "http://localhost:1234/v1"
    assert cfg.editor_api_key == "lm-studio"
    assert cfg.editor_model == "local"
    assert cfg.reviewer_base_url == cfg.editor_base_url
    assert cfg.reviewer_api_key == cfg.editor_api_key
    assert cfg.reviewer_model == cfg.editor_model
    assert cfg.fidelity_base_url == cfg.reviewer_base_url
    assert cfg.fidelity_api_key == cfg.reviewer_api_key
    assert cfg.fidelity_model == cfg.reviewer_model
    assert cfg.default_max_workers == 4
    assert cfg.input_path == "books"
    assert cfg.output_path == "output"


def test_load_config_from_env(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "secret-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-4")
    monkeypatch.setenv("MAX_WORKERS", "8")
    monkeypatch.setenv("INPUT_PATH", "input_books")
    monkeypatch.setenv("OUTPUT_PATH", "output_books")

    cfg = load_config()
    assert cfg.editor_base_url == "https://api.example.com/v1"
    assert cfg.editor_api_key == "secret-key"
    assert cfg.editor_model == "gpt-4"
    assert cfg.reviewer_base_url == cfg.editor_base_url
    assert cfg.fidelity_base_url == cfg.editor_base_url
    assert cfg.default_max_workers == 8
    assert cfg.input_path == "input_books"
    assert cfg.output_path == "output_books"


def test_load_config_role_specific(monkeypatch):
    monkeypatch.setenv("EDITOR_BASE_URL", "http://editor.local/v1")
    monkeypatch.setenv("EDITOR_API_KEY", "editor-key")
    monkeypatch.setenv("EDITOR_MODEL", "editor-model")
    monkeypatch.setenv("REVIEWER_BASE_URL", "http://reviewer.local/v1")
    monkeypatch.setenv("REVIEWER_API_KEY", "reviewer-key")
    monkeypatch.setenv("REVIEWER_MODEL", "reviewer-model")
    monkeypatch.setenv("FIDELITY_BASE_URL", "http://fidelity.local/v1")
    monkeypatch.setenv("FIDELITY_API_KEY", "fidelity-key")
    monkeypatch.setenv("FIDELITY_MODEL", "fidelity-model")

    cfg = load_config()
    assert cfg.editor_base_url == "http://editor.local/v1"
    assert cfg.editor_api_key == "editor-key"
    assert cfg.editor_model == "editor-model"
    assert cfg.reviewer_base_url == "http://reviewer.local/v1"
    assert cfg.reviewer_api_key == "reviewer-key"
    assert cfg.reviewer_model == "reviewer-model"
    assert cfg.fidelity_base_url == "http://fidelity.local/v1"
    assert cfg.fidelity_api_key == "fidelity-key"
    assert cfg.fidelity_model == "fidelity-model"


def test_config_immutable():
    cfg = Config(
        editor_base_url="e-url",
        editor_api_key="e-key",
        editor_model="e-model",
        reviewer_base_url="r-url",
        reviewer_api_key="r-key",
        reviewer_model="r-model",
        fidelity_base_url="f-url",
        fidelity_api_key="f-key",
        fidelity_model="f-model",
        default_max_workers=1,
        input_path="in",
        output_path="out",
    )
    with pytest.raises(AttributeError):
        cfg.editor_model = "other"


def test_cli_values_flow_to_unspecified_roles_and_override_invalid_worker_env(monkeypatch, tmp_path):
    save_config({"editor_model": "stored-model", "max_workers": 6})
    monkeypatch.setenv("REVIEWER_API_KEY", "reviewer-key")
    monkeypatch.setenv("MAX_WORKERS", "invalid")

    cfg = load_config(editor=("https://editor.example/v1", None, "cli-model"), max_workers=1)

    assert cfg.editor_model == cfg.fidelity_model == "cli-model"
    assert cfg.editor_base_url == cfg.fidelity_base_url == "https://editor.example/v1"
    assert cfg.reviewer_api_key == cfg.fidelity_api_key == "reviewer-key"
    assert cfg.default_max_workers == 1


def test_dotenv_in_cwd_is_ignored(tmp_path):
    (tmp_path / ".env").write_text("EDITOR_MODEL=dotenv-model\n", encoding="utf-8")
    cfg = load_config()
    assert cfg.editor_model == "local"


def test_save_and_load_config_json_with_permissions(tmp_path):
    saved = save_config(
        {
            "editor_base_url": "https://api.example/v1",
            "editor_api_key": "sk-secret",
            "editor_model": "gpt-4.1",
            "editor_temperature": 0.4,
            "target_language": "Spanish",
            "edit_intensity": "deep",
            "max_workers": 2,
        }
    )
    assert saved == config_path()
    assert saved.parent.name == "stet"
    if os.name == "posix":
        assert stat.S_IMODE(saved.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(saved.stat().st_mode) == 0o600

    cfg = load_config()
    assert cfg.editor_base_url == "https://api.example/v1"
    assert cfg.editor_api_key == "sk-secret"
    assert cfg.editor_model == "gpt-4.1"
    assert cfg.editor_temperature == 0.4
    assert cfg.reviewer_temperature == 0.4
    assert cfg.fidelity_temperature == 0.4
    assert cfg.target_language == "Spanish"
    assert cfg.edit_intensity == "deep"
    assert cfg.default_max_workers == 2


def test_precedence_cli_over_env_over_stored_config(monkeypatch):
    save_config(
        {
            "editor_model": "stored-model",
            "target_language": "French",
            "edit_intensity": "light",
            "editor_temperature": 0.2,
        }
    )
    monkeypatch.setenv("EDITOR_MODEL", "env-model")
    monkeypatch.setenv("TARGET_LANGUAGE", "German")

    cfg = load_config(editor=(None, None, "cli-model"), edit_intensity="deep", editor_temperature=0.8)
    assert cfg.editor_model == "cli-model"
    assert cfg.target_language == "German"
    assert cfg.edit_intensity == "deep"
    assert cfg.editor_temperature == 0.8


def test_rejects_invalid_temperature_intensity_or_corrupt_json(monkeypatch):
    with pytest.raises(ValueError, match="temperature"):
        load_config(editor_temperature=2.5)
    with pytest.raises(ValueError, match="temperature"):
        load_config(editor_temperature=-0.1)
    with pytest.raises(ValueError, match="intensity"):
        load_config(edit_intensity="invalid")  # type: ignore[arg-type]

    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="config"):
        load_config()
    path.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
    with pytest.raises(ValueError, match="config"):
        load_config()


def test_rejects_nonpositive_or_malformed_worker_settings(monkeypatch):
    monkeypatch.setenv("MAX_WORKERS", "invalid")
    with pytest.raises(ValueError, match="positive integer"):
        load_config()
    with pytest.raises(ValueError, match="at least 1"):
        load_config(max_workers=0)


def test_whitespace_only_worker_and_chunk_env_fall_through(monkeypatch):
    monkeypatch.setenv("MAX_WORKERS", "   ")
    monkeypatch.setenv("MAX_CHUNK_TOKENS", "   ")

    defaults = load_config()
    assert defaults.default_max_workers == 4
    assert defaults.max_chunk_tokens == 3000

    save_config({"max_workers": 6, "max_chunk_tokens": 1234})
    stored = load_config()
    assert stored.default_max_workers == 6
    assert stored.max_chunk_tokens == 1234


def test_whitespace_only_stored_temperature_inherits_role_fallback():
    save_config({"reviewer_temperature": "   "})

    cfg = load_config(editor_temperature=0.7)

    assert cfg.editor_temperature == 0.7
    assert cfg.reviewer_temperature == 0.7
    assert cfg.fidelity_temperature == 0.7


def test_explicit_empty_style_guide_clears_env_and_stored(monkeypatch):
    save_config({"style_guide": "From config"})
    monkeypatch.setenv("STYLE_GUIDE", "From env")

    assert load_config(style_guide="").style_guide == ""
    assert load_config(style_guide="   ").style_guide == ""


def test_style_guide_file_and_precedence(tmp_path, monkeypatch):
    from stet.config import load_style_guide

    guide_file = tmp_path / "style.md"
    guide_file.write_text("  Use British English.\nKeep honorifics.  \n", encoding="utf-8")
    assert load_style_guide(guide_file) == "Use British English.\nKeep honorifics."

    with pytest.raises(ValueError, match="Style guide"):
        load_style_guide(tmp_path / "missing.md")

    save_config({"style_guide": "From config"})
    assert load_config().style_guide == "From config"

    monkeypatch.setenv("STYLE_GUIDE", "From env")
    assert load_config().style_guide == "From env"

    assert load_config(style_guide="From CLI").style_guide == "From CLI"


def test_named_profiles_save_list_load_precedence_and_delete(monkeypatch):
    from stet.config import delete_profile, list_profiles, save_profile

    save_config({"editor_model": "base-model", "target_language": "English"})
    save_profile("jp-en", {"editor_model": "gpt-4.1", "target_language": "English", "edit_intensity": "deep"})
    save_profile("es-light", {"target_language": "Spanish", "edit_intensity": "light"})

    assert list_profiles() == ["es-light", "jp-en"]

    cfg = load_config(profile="jp-en")
    assert cfg.editor_model == "gpt-4.1"
    assert cfg.edit_intensity == "deep"

    # Env and CLI still override profile
    monkeypatch.setenv("STET_PROFILE", "es-light")
    monkeypatch.setenv("TARGET_LANGUAGE", "French")
    cfg_env = load_config()
    assert cfg_env.target_language == "French"
    assert cfg_env.edit_intensity == "light"
    assert cfg_env.editor_model == "base-model"

    with pytest.raises(ValueError, match="Unknown profile"):
        load_config(profile="nonexistent")

    assert delete_profile("jp-en") is True
    assert delete_profile("jp-en") is False
    assert list_profiles() == ["es-light"]


def test_provider_presets_resolve_and_apply_in_load_config(monkeypatch):
    from stet.config import PROVIDER_PRESETS, resolve_provider_preset

    assert "ollama" in PROVIDER_PRESETS
    assert "openai" in PROVIDER_PRESETS
    preset = resolve_provider_preset("OLLAMA")
    assert preset.base_url == "http://localhost:11434/v1"

    with pytest.raises(ValueError, match="Unknown provider preset"):
        resolve_provider_preset("does-not-exist")

    cfg = load_config(preset="ollama")
    assert cfg.editor_base_url == "http://localhost:11434/v1"
    assert cfg.editor_api_key == "ollama"

    # Explicit CLI base URL and env API key still win over preset
    monkeypatch.setenv("EDITOR_API_KEY", "sk-live-secret")
    cfg_cloud = load_config(preset="openai", editor=(None, None, "gpt-4.1"))
    assert cfg_cloud.editor_base_url == "https://api.openai.com/v1"
    assert cfg_cloud.editor_api_key == "sk-live-secret"
    assert cfg_cloud.editor_model == "gpt-4.1"


def test_provider_preset_overrides_stored_config_and_does_not_leak_local_key():
    save_config({"editor_base_url": "http://localhost:1234/v1", "editor_api_key": "lm-studio", "editor_model": "local"})
    cfg = load_config(preset="ollama")
    assert cfg.editor_base_url == "http://localhost:11434/v1"
    assert cfg.editor_model == "llama3.2"
    assert cfg.editor_api_key == "ollama"

    save_config({})
    cfg_openai = load_config(preset="openai")
    assert cfg_openai.editor_base_url == "https://api.openai.com/v1"
    assert cfg_openai.editor_api_key == ""


def test_preset_does_not_leak_lm_studio_key_to_cloud_and_env_url_wins(monkeypatch):
    save_config({"editor_base_url": "http://localhost:1234/v1", "editor_api_key": "lm-studio", "editor_model": "local"})
    cfg_openai = load_config(preset="openai")
    assert cfg_openai.editor_base_url == "https://api.openai.com/v1"
    assert cfg_openai.editor_api_key == ""
    assert cfg_openai.editor_model == "gpt-4.1-mini"

    monkeypatch.setenv("EDITOR_BASE_URL", "https://custom-proxy.example/v1")
    cfg_env = load_config(preset="openai")
    assert cfg_env.editor_base_url == "https://custom-proxy.example/v1"
