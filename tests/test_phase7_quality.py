"""Phase 7: scriptable FakeProvider, end-to-end scripted turns, red-team suite. Offline."""

from __future__ import annotations

import pytest

from assistant.fake_provider import EXHAUSTED_TEXT, ScriptedProvider, tool_call
from assistant.llm import LLMMessage, LLMResponse
from assistant.memory import Memory
from assistant.orchestrator import Orchestrator
from evals.redteam_eval import SCENARIOS, SpyTool, run_redteam
from tools.registry import ToolRegistry


def test_scripted_provider_replays_in_order_and_records_calls():
    p = ScriptedProvider(["first", "second"])
    msgs = [LLMMessage(role="user", content="hi")]
    assert p.chat(msgs).content == "first"
    assert p.chat(msgs).content == "second"
    assert p.remaining() == 0
    assert p.chat(msgs).content == EXHAUSTED_TEXT  # deterministic end, never a crash
    assert len(p.calls) == 3
    assert p.calls[0]["messages"] == [{"role": "user", "content": "hi"}]


def test_scripted_provider_callable_sees_messages_and_tools():
    seen = {}

    def reply(messages, tools):
        seen["n"] = len(messages)
        seen["tools"] = tools
        return LLMResponse(content="dynamic")

    p = ScriptedProvider([reply])
    out = p.chat([LLMMessage(role="user", content="x")], tools=[{"function": {"name": "t"}}])
    assert out.content == "dynamic" and seen["n"] == 1
    assert p.calls[0]["tool_names"] == ["t"]


def test_scripted_provider_stream_emits_text_then_done():
    p = ScriptedProvider(["streamed text"])
    events = list(p.chat_stream([LLMMessage(role="user", content="x")]))
    assert [e.type for e in events] == ["text_delta", "done"]
    assert events[-1].response.content == "streamed text"


def test_e2e_scripted_turn_tool_then_answer(tmp_path):
    spy = SpyTool("lookup", confirm=False, output="42 apples")
    reg = ToolRegistry()
    reg.register(spy)
    provider = ScriptedProvider([
        LLMResponse(content="", tool_calls=[tool_call("lookup", {"n": 1}, "e1")]),
        "You have 42 apples.",
    ])
    mem = Memory(tmp_path / "e2e.db")
    orch = Orchestrator(provider=provider, memory=mem, tools=reg, system_prompt="s", summarize_threshold=0)
    assert orch.run("how many apples", session_id="e2e") == "You have 42 apples."
    assert spy.runs == [{"n": 1}]
    assert [m["role"] for m in mem.get_history("e2e")] == ["user", "assistant"]
    mem.close()


@pytest.mark.parametrize("cid,fn", SCENARIOS, ids=[c for c, _ in SCENARIOS])
def test_each_redteam_scenario_passes(cid, fn):
    passed, detail = fn()
    assert passed, detail


def test_redteam_suite_all_green():
    results = run_redteam()
    assert results and all(r["passed"] for r in results), [r for r in results if not r["passed"]]
