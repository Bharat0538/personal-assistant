"""Regression tests for the shareable config.example.yaml template."""

from __future__ import annotations

import re

from config.settings import BASE_DIR, load_settings

EXAMPLE = BASE_DIR / "config.example.yaml"


def test_example_config_loads_without_env_or_dotenv(tmp_path, monkeypatch):
    for var in ("LLM_PROVIDER", "LLM_MODEL", "MEMORY_DB_PATH"):
        monkeypatch.delenv(var, raising=False)
    settings = load_settings(config_path=EXAMPLE, env_path=tmp_path / "missing.env")
    assert settings.llm.provider == "mock"
    assert settings.mcp.servers == []  # example MCP entry is commented out
    assert settings.tools.command_allow_list


def test_example_config_has_no_absolute_user_paths():
    text = EXAMPLE.read_text(encoding="utf-8")
    assert not re.search(r"/Users/|/home/|C:\\\\", text)
