"""End-to-end tests for the orchestrator with the mock provider."""

from __future__ import annotations

from assistant.llm import create_provider
from assistant.memory import Memory
from assistant.orchestrator import Orchestrator
from tools.registry import ToolRegistry
from tools.builtin import CalculatorTool, SystemCommandTool


def _build(tmp_path, extra_tools=None):
    memory = Memory(tmp_path / "test.db")
    reg = ToolRegistry()
    reg.register(CalculatorTool())
    reg.register(SystemCommandTool(allow_list=["echo", "ls"]))
    if extra_tools:
        extra_tools(reg)
    provider = create_provider("mock", "mock-model")
    orch = Orchestrator(
        provider=provider,
        memory=memory,
        tools=reg,
        system_prompt="You are a helpful assistant.",
    )
    return orch, memory


def test_math_turn(tmp_path):
    orch, memory = _build(tmp_path)
    reply = orch.run("What is 25 + 17 * 2?", session_id="s1")
    assert reply.strip() == "59"
    history = orch.get_history("s1")
    assert history[0] == {"role": "user", "content": "What is 25 + 17 * 2?"}
    assert history[-1]["role"] == "assistant"
    assert "59" in history[-1]["content"]
    memory.close()


def test_tool_output_flows_back(tmp_path):
    orch, memory = _build(tmp_path)
    reply = orch.run("echo hello from tool", session_id="s1")
    assert "hello from tool" in reply
    memory.close()


def test_conversation_history_persists(tmp_path):
    orch, memory = _build(tmp_path)
    orch.run("Hello there", session_id="s1")
    orch.run("What is 2 + 2?", session_id="s1")
    history = orch.get_history("s1")
    assert len(history) == 4
    memory.close()


def test_clear_history(tmp_path):
    orch, memory = _build(tmp_path)
    orch.run("Hello there", session_id="s1")
    orch.clear_history("s1")
    assert orch.get_history("s1") == []
    memory.close()


def test_sessions_are_isolated(tmp_path):
    orch, memory = _build(tmp_path)
    orch.run("Hello A", session_id="a")
    orch.run("Hello B", session_id="b")
    assert len(orch.get_history("a")) == 2
    assert len(orch.get_history("b")) == 2
    memory.close()


def test_plugin_tool_used_by_mock(tmp_path):
    from plugins.loader import PluginLoader

    orch, memory = _build(tmp_path)
    report = PluginLoader("plugins").load_all(orch.tools)
    assert report.loaded
    reply = orch.run("What time is it?", session_id="s1")
    assert reply and "I received your message" not in reply
    memory.close()
