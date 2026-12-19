"""Tests for `--doctor` (assistant/doctor.py and the CLI flag)."""

from __future__ import annotations

import os
import socket
import sqlite3
import sys

import pytest

import assistant.doctor as doctor
import ui.cli as cli
from assistant.doctor import (
    FAIL,
    OK,
    WARN,
    check_command_allow_list,
    check_db_writable,
    check_fts5,
    check_plugins,
    check_provider,
    check_python,
    check_sqlite_vec,
    format_report,
    has_failures,
    run_doctor,
)
from config.settings import Settings


def _settings(tmp_path, **llm) -> Settings:
    settings = Settings()
    settings.memory.db_path = str(tmp_path / "data" / "assistant.db")
    settings.plugins.enabled = False
    settings.plugins.plugins_dir = str(tmp_path / "plugins")
    settings.llm.provider = llm.get("provider", "mock")
    settings.tools.command_allow_list = ["ls"]
    return settings


@pytest.fixture(autouse=True)
def _clean_key_env(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY",
                 "GOOGLE_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_python_version_must_be_at_least_3_11():
    assert check_python((3, 10, 12)).status == FAIL
    assert check_python((3, 11, 0)).status == OK
    assert check_python((3, 13, 1)).status == OK


def test_mock_provider_needs_no_key(tmp_path):
    assert check_provider(_settings(tmp_path, provider="mock")).status == OK


def test_keyed_provider_without_key_fails_and_names_only_the_variable(tmp_path):
    result = check_provider(_settings(tmp_path, provider="openai"))
    assert result.status == FAIL
    assert "OPENAI_API_KEY" in result.message
    assert result.fix


def test_key_presence_is_reported_without_printing_the_value(tmp_path, monkeypatch):
    secret = "sk-test-SECRET-VALUE-do-not-print"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    settings = _settings(tmp_path, provider="openai")

    result = check_provider(settings)
    assert result.status == OK
    assert "OPENAI_API_KEY" in result.message

    report = format_report(run_doctor(settings))
    assert secret not in report
    assert secret not in repr(run_doctor(settings))


def test_gemini_accepts_google_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "placeholder")
    assert check_provider(_settings(tmp_path, provider="gemini")).status == OK


def test_unknown_provider_fails(tmp_path):
    result = check_provider(_settings(tmp_path, provider="not-a-provider"))
    assert result.status == FAIL


def test_db_writable_in_fresh_directory(tmp_path):
    result = check_db_writable(str(tmp_path / "nested" / "assistant.db"))
    assert result.status == OK
    # The check must not create anything on disk.
    assert not (tmp_path / "nested").exists()


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores chmod")
def test_db_not_writable_fails(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        result = check_db_writable(str(locked / "assistant.db"))
        assert result.status == FAIL
    finally:
        locked.chmod(0o700)


def test_fts5_is_available():
    assert check_fts5().status == OK


def test_fts5_missing_fails(monkeypatch):
    real_connect = sqlite3.connect

    class NoFts5Connection:
        def __init__(self, *_a, **_k):
            self._conn = real_connect(":memory:")

        def execute(self, sql, *a):
            if "fts5" in sql.lower():
                raise sqlite3.OperationalError("no such module: fts5")
            return self._conn.execute(sql, *a)

        def close(self):
            self._conn.close()

    monkeypatch.setattr(doctor.sqlite3, "connect", NoFts5Connection)
    assert check_fts5().status == FAIL


def test_sqlite_vec_missing_only_warns(monkeypatch):
    monkeypatch.setitem(sys.modules, "sqlite_vec", None)  # forces ImportError
    assert check_sqlite_vec().status == WARN


def test_plugin_report_ok_when_all_load(tmp_path):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "good.py").write_text(
        "def register(registry):\n    pass\n", encoding="utf-8"
    )
    settings = _settings(tmp_path)
    settings.plugins.enabled = True
    settings.plugins.plugins_dir = str(plugins)
    result = check_plugins(settings)
    assert result.status == OK
    assert "1 plugin(s) loaded" in result.message


def test_plugin_failure_warns_with_plugin_name(tmp_path):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "broken.py").write_text("X = 1\n", encoding="utf-8")  # no register()
    settings = _settings(tmp_path)
    settings.plugins.enabled = True
    settings.plugins.plugins_dir = str(plugins)
    result = check_plugins(settings)
    assert result.status == WARN
    assert "broken" in result.message


def test_empty_command_allow_list_warns(tmp_path):
    settings = _settings(tmp_path)
    settings.tools.command_allow_list = []
    assert check_command_allow_list(settings).status == WARN


def test_populated_command_allow_list_is_ok(tmp_path):
    assert check_command_allow_list(_settings(tmp_path)).status == OK


def test_run_doctor_makes_no_network_calls(tmp_path, monkeypatch):
    def _no_network(*_a, **_k):
        raise AssertionError("doctor must not open sockets")

    monkeypatch.setattr(socket, "socket", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    results = run_doctor(_settings(tmp_path, provider="openai"))
    assert results  # ran to completion without touching the network


def test_has_failures_drives_exit_status(tmp_path):
    assert has_failures(run_doctor(_settings(tmp_path, provider="mock"))) is False
    assert has_failures(run_doctor(_settings(tmp_path, provider="bogus"))) is True


def test_cli_doctor_flag_exit_code_and_no_orchestrator(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", lambda: _settings(tmp_path, provider="mock"))

    def _boom(*_a, **_k):
        raise AssertionError("--doctor must not build the orchestrator")

    monkeypatch.setattr(cli, "build_orchestrator", _boom)
    assert cli.main(["--doctor"]) == 0
    out = capsys.readouterr().out
    assert "[OK] python" in out
    assert "Summary:" in out


def test_cli_doctor_flag_returns_1_on_fail(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", lambda: _settings(tmp_path, provider="bogus"))
    assert cli.main(["--doctor"]) == 1
    assert "[FAIL] provider" in capsys.readouterr().out
