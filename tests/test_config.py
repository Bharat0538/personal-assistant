"""Tests for configuration loading."""

from __future__ import annotations

from config.settings import load_settings


def test_defaults_when_no_files(tmp_path, monkeypatch):
    for var in ("LLM_PROVIDER", "LLM_MODEL", "ASSISTANT_NAME", "MEMORY_DB_PATH"):
        monkeypatch.delenv(var, raising=False)
    settings = load_settings(
        config_path=tmp_path / "missing.yaml",
        env_path=tmp_path / "missing.env",
    )
    assert settings.assistant.name == "Assistant"
    assert settings.llm.provider == "openai"
    assert settings.tools.web_search is True
    assert settings.voice.enabled is False


def test_yaml_values_loaded(tmp_path, monkeypatch):
    for var in ("LLM_PROVIDER", "LLM_MODEL", "ASSISTANT_NAME"):
        monkeypatch.delenv(var, raising=False)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "assistant:\n  name: TestBot\nllm:\n  provider: mock\n  model: test-model\n",
        encoding="utf-8",
    )
    settings = load_settings(
        config_path=cfg,
        env_path=tmp_path / "missing.env",
    )
    assert settings.assistant.name == "TestBot"
    assert settings.llm.provider == "mock"
    assert settings.llm.model == "test-model"


def test_env_overrides_yaml(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "llm:\n  provider: openai\n  model: gpt-4o-mini\n", encoding="utf-8"
    )
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    settings = load_settings(
        config_path=cfg,
        env_path=tmp_path / "missing.env",
    )
    assert settings.llm.provider == "mock"
    assert settings.llm.model == "env-model"


def test_relative_db_path_resolved(tmp_path, monkeypatch):
    for var in ("MEMORY_DB_PATH",):
        monkeypatch.delenv(var, raising=False)
    settings = load_settings(
        config_path=tmp_path / "missing.yaml",
        env_path=tmp_path / "missing.env",
    )
    # default path resolves to the project directory
    assert settings.memory.db_path.endswith("data/assistant.db")
    assert settings.memory.db_path.startswith("/")


def test_api_key_selected_by_provider(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-anthropic-test")
    env = tmp_path / "missing.env"

    cfg.write_text("llm:\n  provider: openai\n  model: gpt-4o-mini\n", encoding="utf-8")
    assert load_settings(config_path=cfg, env_path=env).llm.api_key == "sk-openai-test"

    cfg.write_text("llm:\n  provider: anthropic\n  model: claude\n", encoding="utf-8")
    assert load_settings(config_path=cfg, env_path=env).llm.api_key == "sk-anthropic-test"

    cfg.write_text("llm:\n  provider: mock\n  model: mock-model\n", encoding="utf-8")
    assert load_settings(config_path=cfg, env_path=env).llm.api_key == ""
