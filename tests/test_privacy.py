import pytest

from assistant.llm import LLMMessage, LLMProvider, LLMResponse, MockProvider
from assistant.memory import Memory
from assistant.privacy import (
    EgressBlocked,
    EgressPolicy,
    PrivacyGuardedProvider,
    PrivacyLedger,
    redact_messages,
    redact_text,
)


@pytest.mark.parametrize(
    "secret",
    [
        "sk-ant-api03-abcdefghijklmnop",
        "sk-proj-abcdefghijklmnopqrstuvwx",
        "ghp_abcdefghijklmnopqrstuvwx",
        "github_pat_11ABCDEFG0123456789_abcdefghij",
        "AIzaSyA1234567890abcdefghijklmnopqrstu",
        "xoxb-1234567890-abcdefghij",
        "AKIAABCDEFGHIJKLMNOP",
        "eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.abcdefghijkl",
        "Authorization: Bearer abcdefghijklmnopqrstuv",
    ],
)
def test_redacts_known_secret_formats(secret):
    out, n = redact_text(f"here is {secret} ok")
    assert secret not in out and n >= 1


def test_redacts_private_key_block_and_assignments():
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----"
    out, n = redact_text(f"x\n{pem}\ny")
    assert "MIIabc" not in out and n == 1
    out, n = redact_text("DB_PASSWORD=hunter2 and api_key: 'abc123'")
    assert "hunter2" not in out and "abc123" not in out and "DB_PASSWORD" in out


def test_plain_text_untouched_and_pii_optional():
    text = "Meet bob@example.com at 5, order 12345"
    assert redact_text(text) == (text, 0)
    out, n = redact_text(text, pii=True)
    assert "bob@example.com" not in out and "12345" in out and n == 1


def test_redact_messages_returns_copies():
    msgs = [LLMMessage(role="user", content="token ghp_abcdefghijklmnopqrstuvwx")]
    out, n = redact_messages(msgs)
    assert n == 1 and "ghp_" in msgs[0].content and "ghp_" not in out[0].content


def test_policy_local_only():
    p = EgressPolicy(mode="local_only")
    p.check("mock")
    p.check("ollama", "http://localhost:11434/v1")
    with pytest.raises(EgressBlocked):
        p.check("openai")
    with pytest.raises(EgressBlocked):
        p.check("ollama", "http://192.168.1.5:11434/v1")


def test_policy_allowlist_in_cloud_mode():
    p = EgressPolicy(mode="cloud", allowed_providers=("anthropic",))
    p.check("anthropic")
    p.check("mock")
    with pytest.raises(EgressBlocked):
        p.check("gemini")


class _Capture(LLMProvider):
    def __init__(self):
        super().__init__("cap-model")
        self.seen = None

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=1024, stream=False):
        self.seen = messages
        return LLMResponse(content="ok")


def test_guard_blocks_before_sending(tmp_path):
    inner = _Capture()
    with pytest.raises(EgressBlocked):
        PrivacyGuardedProvider(inner, "openai", EgressPolicy(mode="local_only"))
    assert inner.seen is None


def test_guard_redacts_and_logs_without_content(tmp_path):
    mem = Memory(tmp_path / "t.db")
    ledger = PrivacyLedger(mem)
    inner = _Capture()
    g = PrivacyGuardedProvider(inner, "openai", EgressPolicy(), ledger)
    g.chat([LLMMessage(role="user", content="key sk-ant-api03-abcdefghijklmnop")])
    assert "sk-ant" not in inner.seen[0].content
    (row,) = ledger.summary()
    assert row["provider"] == "openai" and row["requests"] == 1 and row["redactions"] == 1
    cols = [r[1] for r in mem._conn.execute("PRAGMA table_info(egress_log)")]
    assert "content" not in cols


def test_local_provider_not_logged_or_redacted(tmp_path):
    mem = Memory(tmp_path / "t.db")
    ledger = PrivacyLedger(mem)
    g = PrivacyGuardedProvider(MockProvider(), "mock", EgressPolicy(mode="local_only"), ledger)
    g.chat([LLMMessage(role="user", content="hello")])
    assert ledger.summary() == []


def test_config_validates_privacy_mode():
    from config.settings import _dict_to_settings

    assert _dict_to_settings({"privacy": {"mode": "local_only"}}).privacy.mode == "local_only"
    with pytest.raises(ValueError):
        _dict_to_settings({"privacy": {"mode": "yolo"}})


def test_build_orchestrator_local_only_disables_cloud_surfaces(tmp_path):
    from config.settings import _dict_to_settings
    from ui.cli import build_orchestrator

    s = _dict_to_settings(
        {
            "llm": {"provider": "mock", "model": "mock-model"},
            "memory": {"db_path": str(tmp_path / "a.db")},
            "privacy": {"mode": "local_only"},
            "plugins": {"enabled": False},
            "mcp": {"enabled": True, "servers": [{"name": "x", "command": "nope"}]},
        }
    )
    orch = build_orchestrator(s)
    assert "web_search" not in orch.tools.list_tools()
    assert getattr(orch, "_mcp_manager", None) is None


def test_build_orchestrator_refuses_cloud_provider_in_local_only(tmp_path):
    from config.settings import _dict_to_settings
    from ui.cli import build_orchestrator

    s = _dict_to_settings(
        {
            "llm": {"provider": "openai", "model": "gpt-4o-mini", "api_key": "x"},
            "memory": {"db_path": str(tmp_path / "b.db")},
            "privacy": {"mode": "local_only"},
        }
    )
    with pytest.raises(EgressBlocked):
        build_orchestrator(s)


def test_ollama_loopback_is_local_not_redacted_or_logged(tmp_path):
    mem = Memory(tmp_path / "t.db")
    ledger = PrivacyLedger(mem)
    inner = _Capture()
    g = PrivacyGuardedProvider(inner, "ollama", EgressPolicy(), ledger, base_url="http://localhost:11434")
    g.chat([LLMMessage(role="user", content="key sk-ant-api03-abcdefghijklmnop")])
    assert "sk-ant-api03" in inner.seen[0].content
    assert ledger.summary() == []


def test_ollama_remote_host_is_redacted_and_logged(tmp_path):
    mem = Memory(tmp_path / "t.db")
    ledger = PrivacyLedger(mem)
    inner = _Capture()
    g = PrivacyGuardedProvider(inner, "ollama", EgressPolicy(), ledger, base_url="http://192.168.1.20:11434")
    g.chat([LLMMessage(role="user", content="key sk-ant-api03-abcdefghijklmnop")])
    assert "sk-ant" not in inner.seen[0].content
    (row,) = ledger.summary()
    assert row["provider"] == "ollama" and row["requests"] == 1 and row["redactions"] == 1


def test_local_only_skips_user_plugins_with_stderr_notice(tmp_path, monkeypatch, capsys):
    from config.settings import _dict_to_settings
    from plugins.loader import PluginLoader
    from ui.cli import build_orchestrator

    calls = []
    monkeypatch.setattr(PluginLoader, "load_all", lambda self, reg: calls.append(self) or None)
    s = _dict_to_settings(
        {
            "llm": {"provider": "mock", "model": "mock-model"},
            "memory": {"db_path": str(tmp_path / "p.db")},
            "privacy": {"mode": "local_only"},
            "plugins": {"enabled": True, "plugins_dir": str(tmp_path)},
        }
    )
    build_orchestrator(s)
    assert calls == []
    err = capsys.readouterr().err
    assert "plugins" in err and "skipped" in err and "local_only" in err


def test_cloud_mode_still_loads_plugins(tmp_path, monkeypatch):
    from config.settings import _dict_to_settings
    from plugins.loader import PluginLoader
    from ui.cli import build_orchestrator

    calls = []
    from plugins.loader import PluginLoadReport

    def fake_load(self, reg):
        calls.append(self)
        return PluginLoadReport()

    monkeypatch.setattr(PluginLoader, "load_all", fake_load)
    s = _dict_to_settings(
        {
            "llm": {"provider": "mock", "model": "mock-model"},
            "memory": {"db_path": str(tmp_path / "q.db")},
            "privacy": {"mode": "cloud"},
            "plugins": {"enabled": True, "plugins_dir": str(tmp_path)},
        }
    )
    build_orchestrator(s)
    assert len(calls) == 1


def test_build_orchestrator_llm_facts_refuse_cloud_provider_in_local_only(tmp_path):
    """auto_facts='llm' must not fall back to the raw cloud provider under local_only."""
    from config.settings import _dict_to_settings
    from ui.cli import build_orchestrator

    s = _dict_to_settings(
        {
            "llm": {"provider": "openai", "model": "gpt-4o-mini", "api_key": "x"},
            "memory": {"db_path": str(tmp_path / "f.db"), "auto_facts": "llm"},
            "privacy": {"mode": "local_only"},
        }
    )
    with pytest.raises(EgressBlocked):
        build_orchestrator(s)


def test_build_orchestrator_llm_facts_use_guarded_provider_when_local(tmp_path):
    from config.settings import _dict_to_settings
    from ui.cli import build_orchestrator

    s = _dict_to_settings(
        {
            "llm": {"provider": "mock", "model": "mock-model"},
            "memory": {"db_path": str(tmp_path / "g.db"), "auto_facts": "llm"},
            "privacy": {"mode": "local_only"},
            "plugins": {"enabled": False},
        }
    )
    orch = build_orchestrator(s)
    assert isinstance(orch.fact_extractor.provider, PrivacyGuardedProvider)
