import pytest

from stet.config import Config, load_config


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """Remove relevant env vars before each test."""
    monkeypatch.chdir(tmp_path)
    for key in [
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "EDITOR_BASE_URL",
        "EDITOR_API_KEY",
        "EDITOR_MODEL",
        "REVIEWER_BASE_URL",
        "REVIEWER_API_KEY",
        "REVIEWER_MODEL",
        "FIDELITY_BASE_URL",
        "FIDELITY_API_KEY",
        "FIDELITY_MODEL",
        "MAX_WORKERS",
        "INPUT_PATH",
        "OUTPUT_PATH",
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
    (tmp_path / ".env").write_text("EDITOR_MODEL=dotenv\nMAX_WORKERS=invalid\n", encoding="utf-8")
    monkeypatch.setenv("REVIEWER_API_KEY", "reviewer-key")

    cfg = load_config(editor=("https://editor.example/v1", None, "cli-model"), max_workers=1)

    assert cfg.editor_model == cfg.fidelity_model == "cli-model"
    assert cfg.editor_base_url == cfg.fidelity_base_url == "https://editor.example/v1"
    assert cfg.reviewer_api_key == cfg.fidelity_api_key == "reviewer-key"
    assert cfg.default_max_workers == 1


def test_rejects_nonpositive_or_malformed_worker_settings(monkeypatch):
    monkeypatch.setenv("MAX_WORKERS", "invalid")
    with pytest.raises(ValueError, match="positive integer"):
        load_config()
    with pytest.raises(ValueError, match="at least 1"):
        load_config(max_workers=0)
