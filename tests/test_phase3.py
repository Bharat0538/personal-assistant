"""Phase 3 tests: streaming, token/cost accounting, Gemini/Ollama, pluggable search, and compaction."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from assistant.llm import (
    AnthropicProvider,
    GeminiProvider,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    MockProvider,
    OllamaProvider,
    OpenAIProvider,
    TokenUsage,
    create_provider,
    estimate_cost_usd,
)
from assistant.memory import Memory
from assistant.orchestrator import Orchestrator
from config.settings import load_settings
from tools.builtin import CalculatorTool, WebSearchTool
from tools.registry import ToolRegistry
import ui.cli as cli


# --------------------------------------------------------------------------- #
# 3.1 Streaming + Tool-Call Delta Accumulation
# --------------------------------------------------------------------------- #
def test_openai_stream_accumulates_text_and_tool_deltas():
    provider = OpenAIProvider("gpt-6-luna", api_key="test-key")

    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content="Working ",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_abc",
                                type="function",
                                function=SimpleNamespace(
                                    name="calc", arguments='{"expr'
                                ),
                            )
                        ],
                    )
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content="now.",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                type=None,
                                function=SimpleNamespace(
                                    name="ulator", arguments='ession": "2+2"}'
                                ),
                            )
                        ],
                    )
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=20,
                prompt_tokens_details=SimpleNamespace(cached_tokens=40),
            ),
        ),
    ]

    class FakeCompletions:
        def create(self, **kwargs):
            assert kwargs["stream"] is True
            return iter(chunks)

    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )

    deltas: list[str] = []
    final_resp: LLMResponse | None = None
    for ev in provider.chat_stream([LLMMessage(role="user", content="hi")]):
        if ev.type == "text_delta":
            deltas.append(ev.text)
        elif ev.type == "done":
            final_resp = ev.response

    assert "".join(deltas) == "Working now."
    assert final_resp is not None
    assert final_resp.content == "Working now."
    assert final_resp.tool_calls[0]["id"] == "call_abc"
    assert final_resp.tool_calls[0]["function"]["name"] == "calculator"
    assert final_resp.tool_calls[0]["function"]["arguments"] == '{"expression": "2+2"}'
    assert final_resp.usage is not None
    assert final_resp.usage.uncached_input == 60
    assert final_resp.usage.cache_read == 40
    assert final_resp.usage.output == 20


def test_anthropic_stream_emits_deltas_and_parses_usage():
    provider = AnthropicProvider("claude-haiku-5-5", api_key="test-key")

    class FakeStreamCtx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        @property
        def text_stream(self):
            return iter(["Hello ", "world!"])

        def get_final_message(self):
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="Hello world!")],
                usage=SimpleNamespace(
                    input_tokens=50,
                    cache_creation_input_tokens=10,
                    cache_read_input_tokens=100,
                    output_tokens=15,
                ),
            )

    provider._client = SimpleNamespace(
        messages=SimpleNamespace(stream=lambda **kwargs: FakeStreamCtx())
    )

    deltas = []
    final = None
    for ev in provider.chat_stream([LLMMessage(role="user", content="hi")]):
        if ev.type == "text_delta":
            deltas.append(ev.text)
        elif ev.type == "done":
            final = ev.response

    assert deltas == ["Hello ", "world!"]
    assert final is not None
    assert final.content == "Hello world!"
    assert final.usage == TokenUsage(
        uncached_input=50, cache_write=10, cache_read=100, output=15
    )


def test_orchestrator_run_stream_with_mock_provider(tmp_path):
    mem = Memory(tmp_path / "stream.db")
    reg = ToolRegistry()
    reg.register(CalculatorTool())
    orch = Orchestrator(
        provider=MockProvider(),
        memory=mem,
        tools=reg,
        system_prompt="Be helpful.",
    )
    chunks: list[str] = []
    reply = orch.run_stream("What is 10 + 5?", session_id="s1", on_text_delta=chunks.append)
    assert reply == "15"
    assert "".join(chunks).strip() == "15"
    usage = mem.get_usage_summary("s1")
    assert usage["calls"] == 2
    assert usage["total_tokens"] > 0
    mem.close()


# --------------------------------------------------------------------------- #
# 3.2 Token Accounting & Cost Estimation
# --------------------------------------------------------------------------- #
def test_estimate_cost_usd_four_buckets():
    usage = TokenUsage(
        uncached_input=1_000_000,
        cache_write=0,
        cache_read=1_000_000,
        output=1_000_000,
    )
    assert estimate_cost_usd("gpt-6-luna", usage) == pytest.approx(0.61)
    assert estimate_cost_usd("mock-model", usage) == 0.0


# --------------------------------------------------------------------------- #
# 3.3 Ollama & Gemini Providers + Config
# --------------------------------------------------------------------------- #
def test_ollama_provider_factory_and_base_url():
    prov = create_provider("ollama", "gemma4", base_url="http://localhost:11434/v1")
    assert isinstance(prov, OllamaProvider)
    assert prov.provider_name == "ollama"
    assert prov.base_url == "http://localhost:11434/v1"


def test_gemini_message_and_tool_conversion():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "math",
                "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}},
            },
        }
    ]
    g_tools = GeminiProvider._convert_tools(tools)
    assert g_tools[0]["function_declarations"][0]["name"] == "calculator"

    sys_prompt, contents = GeminiProvider._convert_messages(
        [
            LLMMessage(role="system", content="System rules"),
            LLMMessage(role="user", content="Hi"),
            LLMMessage(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": '{"expression": "2+2"}'},
                    }
                ],
            ),
            LLMMessage(role="tool", name="calculator", content='{"ok": true, "output": "4"}'),
        ]
    )
    assert sys_prompt == "System rules"
    assert contents[0]["role"] == "user"
    assert contents[1]["role"] == "model"
    assert contents[1]["parts"][0]["function_call"]["name"] == "calculator"
    assert contents[2]["parts"][0]["function_response"]["response"]["output"] == "4"


def test_config_loads_gemini_and_ollama_env(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    env = tmp_path / "missing.env"
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key-123")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")

    cfg.write_text("llm:\n  provider: gemini\n  model: gemini-4-hydrogen\n", encoding="utf-8")
    s_gem = load_settings(config_path=cfg, env_path=env)
    assert s_gem.llm.api_key == "gem-key-123"

    cfg.write_text("llm:\n  provider: ollama\n  model: gemma4\n", encoding="utf-8")
    s_ol = load_settings(config_path=cfg, env_path=env)
    assert s_ol.llm.base_url == "http://localhost:11434/v1"


# --------------------------------------------------------------------------- #
# 3.4 Pluggable Web Search (Brave / Tavily / Auto)
# --------------------------------------------------------------------------- #
def test_web_search_backend_resolution_and_parsers(monkeypatch):
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert WebSearchTool(provider="auto")._resolve_backend() == ("ddg", "")

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-123")
    assert WebSearchTool(provider="auto")._resolve_backend() == ("tavily", "tvly-123")

    monkeypatch.setenv("BRAVE_API_KEY", "brave-123")
    assert WebSearchTool(provider="auto")._resolve_backend() == ("brave", "brave-123")

    brave_parsed = WebSearchTool._parse_brave_json(
        {"web": {"results": [{"title": "Brave Hit", "url": "brave-result-1", "description": "Fast"}]}}
    )
    assert brave_parsed == [{"title": "Brave Hit", "url": "brave-result-1", "snippet": "Fast"}]

    tavily_parsed = WebSearchTool._parse_tavily_json(
        {"results": [{"title": "Tavily Hit", "url": "tavily-result-1", "content": "Clean"}]}
    )
    assert tavily_parsed == [{"title": "Tavily Hit", "url": "tavily-result-1", "snippet": "Clean"}]


# --------------------------------------------------------------------------- #
# 3.5 Rolling Conversation Compaction & CLI /usage + /compact
# --------------------------------------------------------------------------- #
def test_rolling_compaction_triggers_and_updates_context(tmp_path):
    class SummaryProvider(LLMProvider):
        def __init__(self):
            super().__init__(model="gpt-6-luna")

        def chat(self, messages, tools=None, temperature=0.7, max_tokens=1024, stream=False):
            if "running conversation summary" in (messages[0].content or ""):
                return LLMResponse(
                    content="- Decisions Made: Deploy to Bengaluru",
                    provider="fake",
                    model=self.model,
                    usage=TokenUsage(uncached_input=50, output=10),
                )
            return LLMResponse(
                content="Noted.",
                provider="fake",
                model=self.model,
                usage=TokenUsage(uncached_input=20, output=5),
            )

    mem = Memory(tmp_path / "compact.db")
    orch = Orchestrator(
        provider=SummaryProvider(),
        memory=mem,
        tools=ToolRegistry(),
        system_prompt="Help.",
        summarize_threshold=6,
    )
    orch.run("Turn 1: Deploy to Bengaluru", session_id="s1")
    orch.run("Turn 2: Use SQLite WAL", session_id="s1")
    orch.run("Turn 3: Keep latency low", session_id="s1")

    summary, up_to_id = mem.get_session_summary("s1")
    assert "Deploy to Bengaluru" in summary
    assert up_to_id > 0

    ctx = mem.get_context("s1")
    assert any("Summary of earlier conversation:" in m["content"] for m in ctx)
    mem.close()


def test_cli_usage_and_compact_commands(tmp_path, monkeypatch, capsys):
    settings = cli.load_settings()
    settings.memory.db_path = str(tmp_path / "cli_p3.db")
    settings.llm.provider = "mock"
    settings.llm.model = "mock-model"
    settings.plugins.enabled = False
    monkeypatch.setattr(cli, "load_settings", lambda: settings)

    inputs = iter(["Hello 1", "Hello 2", "/usage", "/compact", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    rc = cli.main(["--session", "s1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Session 's1' usage:" in out
    assert "Session history compacted into summary." in out
