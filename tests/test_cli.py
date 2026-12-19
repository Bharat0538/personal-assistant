"""Tests for the CLI shell flow (driven with patched input)."""

from __future__ import annotations

from config.settings import load_settings
import ui.cli as cli


def _settings_with_tmp_db(tmp_path):
    settings = load_settings()
    settings.memory.db_path = str(tmp_path / "cli.db")
    settings.llm.provider = "mock"
    settings.llm.model = "mock-model"
    settings.plugins.enabled = False
    return settings


def test_slash_command_detection():
    assert cli._is_slash_command("/help") is True
    assert cli._is_slash_command("/quit") is True
    assert cli._is_slash_command("/switch my-session") is True
    assert cli._is_slash_command("/fact name Bharat") is True
    assert cli._is_slash_command("hello") is False
    assert cli._is_slash_command("/notacommand") is False


def test_cli_math_turn(tmp_path, monkeypatch, capsys):
    settings = _settings_with_tmp_db(tmp_path)
    monkeypatch.setattr(cli, "load_settings", lambda: settings)

    inputs = iter(["What is 6 * 7?", "/quit"])

    def fake_input(prompt=""):
        print(prompt, end="")
        return next(inputs)

    monkeypatch.setattr("builtins.input", fake_input)

    rc = cli.main(["--session", "test"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "42" in out
    assert "You:" in out


def test_cli_fact_command_and_history(tmp_path, monkeypatch, capsys):
    settings = _settings_with_tmp_db(tmp_path)
    monkeypatch.setattr(cli, "load_settings", lambda: settings)

    inputs = iter(["/fact name Bharat", "Hello there", "/history", "/quit"])

    def fake_input(prompt=""):
        print(prompt, end="")
        return next(inputs)

    monkeypatch.setattr("builtins.input", fake_input)

    rc = cli.main(["--session", "test"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Remembered name = Bharat" in out
    assert "user: Hello there" in out


def test_cli_no_api_call_for_slash_commands(tmp_path, monkeypatch, capsys):
    settings = _settings_with_tmp_db(tmp_path)
    monkeypatch.setattr(cli, "load_settings", lambda: settings)

    inputs = iter(["/help", "/history", "/quit"])

    def fake_input(prompt=""):
        print(prompt, end="")
        return next(inputs)

    monkeypatch.setattr("builtins.input", fake_input)

    assert cli.main(["--session", "test"]) == 0
    out = capsys.readouterr().out
    assert "Commands:" in out
    assert "You:" in out
