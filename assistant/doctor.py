"""Local self-diagnosis for the personal assistant (`python main.py --doctor`).

Every check is local: no network calls, no model calls. API keys are only
checked for *presence* of their environment variable; values are never read
into output, and only variable names are ever printed.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from config.settings import Settings
from plugins.loader import PluginLoader
from tools.registry import ToolRegistry

OK = "OK"
WARN = "WARN"
FAIL = "FAIL"

# Env var(s) that can supply the API key for each keyed provider.
PROVIDER_KEY_ENV: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}
# Providers that need no key (offline mock, or a local Ollama server).
KEYLESS_PROVIDERS = {"mock", "ollama"}
GENERIC_KEY_ENV = "LLM_API_KEY"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # OK | WARN | FAIL
    message: str
    fix: str = ""


def check_python(version_info: Optional[tuple[int, ...]] = None) -> CheckResult:
    info = tuple(sys.version_info if version_info is None else version_info)
    version = ".".join(str(part) for part in info[:3])
    if info[:2] >= (3, 11):
        return CheckResult("python", OK, f"Python {version}")
    return CheckResult(
        "python",
        FAIL,
        f"Python {version} is older than 3.11",
        fix="install Python 3.11+ and recreate the virtualenv",
    )


def check_provider(settings: Settings) -> CheckResult:
    provider = str(settings.llm.provider).lower()
    if provider in KEYLESS_PROVIDERS:
        return CheckResult("provider", OK, f"'{provider}' needs no API key")
    if provider not in PROVIDER_KEY_ENV:
        known = ", ".join(sorted({*KEYLESS_PROVIDERS, *PROVIDER_KEY_ENV}))
        return CheckResult(
            "provider",
            FAIL,
            f"unknown provider '{provider}'",
            fix=f"set llm.provider to one of: {known}",
        )

    candidates = (*PROVIDER_KEY_ENV[provider], GENERIC_KEY_ENV)
    if any(os.environ.get(name) for name in candidates):
        present = [name for name in candidates if os.environ.get(name)]
        return CheckResult(
            "provider",
            OK,
            f"'{provider}' key env var is set ({', '.join(present)})",
        )
    return CheckResult(
        "provider",
        FAIL,
        f"'{provider}' needs an API key, but none of {', '.join(candidates)} is set",
        fix=f"add {PROVIDER_KEY_ENV[provider][0]}=... to .env (never commit .env)",
    )


def check_db_writable(db_path: str) -> CheckResult:
    path = Path(db_path)
    # Find the nearest existing ancestor directory without creating anything.
    directory = path.parent
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent

    problems: list[str] = []
    if not directory.is_dir() or not os.access(directory, os.W_OK):
        problems.append(f"directory {directory} is not writable")
    if path.exists() and (not path.is_file() or not os.access(path, os.W_OK)):
        problems.append(f"file {path} is not writable")

    if problems:
        return CheckResult(
            "database",
            FAIL,
            "; ".join(problems),
            fix="fix permissions or point memory.db_path (or MEMORY_DB_PATH) at a writable location",
        )
    return CheckResult("database", OK, f"database path writable: {path}")


def check_fts5() -> CheckResult:
    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE VIRTUAL TABLE probe USING fts5(content)")
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return CheckResult(
            "sqlite-fts5",
            FAIL,
            f"FTS5 unavailable: {exc}",
            fix="use a Python build linked against SQLite with FTS5 (python.org and Homebrew builds include it)",
        )
    return CheckResult("sqlite-fts5", OK, f"FTS5 available (SQLite {sqlite3.sqlite_version})")


def check_sqlite_vec() -> CheckResult:
    try:
        import sqlite_vec  # type: ignore[import-not-found]  # noqa: F401
    except Exception:  # noqa: BLE001 - any import failure means "not usable"
        return CheckResult(
            "sqlite-vec",
            WARN,
            "sqlite-vec not importable; vector search uses the pure-Python fallback",
            fix="pip install 'sqlite-vec>=0.1.6' (optional, for faster hybrid search)",
        )
    return CheckResult("sqlite-vec", OK, "sqlite-vec importable")


def check_plugins(settings: Settings) -> CheckResult:
    if not settings.plugins.enabled:
        return CheckResult("plugins", OK, "plugin loading disabled in config")

    plugins_dir = settings.plugins.plugins_dir
    report = PluginLoader(plugins_dir).load_all(ToolRegistry())
    if not report.plugins:
        return CheckResult("plugins", OK, f"no plugins found in {plugins_dir}")
    if report.failed:
        names = ", ".join(p.name for p in report.failed)
        return CheckResult(
            "plugins",
            WARN,
            f"{len(report.failed)} plugin(s) failed to load: {names}",
            fix=f"fix or remove these files in {plugins_dir} (the error is printed at startup)",
        )
    return CheckResult("plugins", OK, f"{len(report.loaded)} plugin(s) loaded")


def check_command_allow_list(settings: Settings) -> CheckResult:
    if not settings.tools.system_commands:
        return CheckResult("command-allow-list", OK, "run_command disabled (tools.system_commands: false)")
    allowed = settings.tools.command_allow_list
    if allowed:
        return CheckResult("command-allow-list", OK, f"{len(allowed)} command(s) allow-listed")
    return CheckResult(
        "command-allow-list",
        WARN,
        "allow-list is empty, so run_command will refuse every command",
        fix="add command heads under tools.command_allow_list in config.yaml",
    )


def run_doctor(settings: Settings) -> list[CheckResult]:
    """Run every local check and return the results in display order."""
    return [
        check_python(),
        check_provider(settings),
        check_db_writable(settings.memory.db_path),
        check_fts5(),
        check_sqlite_vec(),
        check_plugins(settings),
        check_command_allow_list(settings),
    ]


def has_failures(results: list[CheckResult]) -> bool:
    return any(r.status == FAIL for r in results)


def format_report(results: list[CheckResult]) -> str:
    lines: list[str] = []
    for r in results:
        lines.append(f"[{r.status}] {r.name}: {r.message}")
        if r.status != OK and r.fix:
            lines.append(f"       fix: {r.fix}")
    fails = sum(1 for r in results if r.status == FAIL)
    warns = sum(1 for r in results if r.status == WARN)
    lines.append(f"Summary: {fails} FAIL, {warns} WARN")
    return "\n".join(lines)


__all__ = [
    "CheckResult",
    "FAIL",
    "OK",
    "WARN",
    "format_report",
    "has_failures",
    "run_doctor",
]
