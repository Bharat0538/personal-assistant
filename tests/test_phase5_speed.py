"""Phase 5: instant intents, small decider, latency clocks, offline bench. Fake clocks only."""

from __future__ import annotations

from datetime import datetime

import pytest

from assistant.clocks import LatencyRecorder
from assistant.decider import Decision, ModelDecider, RuleDecider
from assistant.fake_provider import ScriptedProvider
from assistant.instant import match_instant
from assistant.memory import Memory
from assistant.orchestrator import Orchestrator
from config.settings import _dict_to_settings
from tools.builtin import CalculatorTool
from tools.registry import Tool, ToolRegistry, ToolResult

NOW = datetime(2026, 12, 19, 10, 30).astimezone()


class FakeTimer:
    """Deterministic clock: each call advances by `step` seconds."""

    def __init__(self, step: float = 0.01) -> None:
        self.t = 0.0
        self.step = step

    def __call__(self) -> float:
        self.t += self.step
        return self.t


class ScreenTool(Tool):
    def __init__(self):
        super().__init__(
            name="open_on_screen",
            description="fake",
            parameters={"type": "object", "properties": {}},
            requires_confirmation=True,
        )
        self.runs = []

    def run(self, **kwargs):
        self.runs.append(kwargs)
        return ToolResult(ok=True, output="opened")


@pytest.fixture()
def mem(tmp_path):
    m = Memory(tmp_path / "p5.db")
    yield m
    m.close()


def _orch(mem, provider, tools=None, **kw):
    reg = tools or ToolRegistry()
    reg.register(CalculatorTool()) if tools is None else None
    return Orchestrator(
        provider=provider, memory=mem, tools=reg, system_prompt="sys",
        summarize_threshold=0, now_fn=lambda: NOW, **kw,
    )


# ---------------- instant intents ----------------
def test_time_intent_uses_injected_clock():
    r = match_instant("What time is it?", NOW)
    assert r.intent == "time" and r.text == "It's 10:30."


def test_date_intent():
    r = match_instant("what's the date", NOW)
    assert r.intent == "date" and "2026-12-19" in r.text


def test_math_intent_is_evaluated_locally():
    r = match_instant("what is 25 + 17 * 2", NOW)
    assert r.intent == "math" and "59" in r.text


def test_math_bomb_is_not_instant_and_falls_through():
    assert match_instant("9**9**9", NOW) is None


def test_plain_chat_is_not_instant():
    assert match_instant("tell me a joke about cats", NOW) is None


def test_screen_intent_yields_tool_call_not_direct_action():
    r = match_instant("open Safari on screen B", NOW)
    assert r.tool == "open_on_screen"
    assert r.args == {"app": "Safari", "screen": "B"}
    assert r.text == ""


# ---------------- orchestrator: instant path ----------------
def test_instant_time_turn_makes_no_model_call(mem):
    provider = ScriptedProvider(["should not be used"])
    orch = _orch(mem, provider, instant_router=lambda t, n: match_instant(t, n))
    assert orch.run("what time is it", session_id="s") == "It's 10:30."
    assert provider.calls == []
    assert [m["role"] for m in mem.get_history("s")] == ["user", "assistant"]


def test_instant_screen_intent_still_requires_confirmation(mem):
    screen = ScreenTool()
    reg = ToolRegistry()
    reg.register(screen)
    asked = []

    def deny(name, args):
        asked.append((name, args))
        return False

    orch = _orch(mem, ScriptedProvider(["x"]), tools=reg,
                 instant_router=lambda t, n: match_instant(t, n), confirm_tool=deny)
    reply = orch.run("open Safari on screen B", session_id="s")
    assert asked == [("open_on_screen", {"app": "Safari", "screen": "B"})]
    assert screen.runs == []
    assert "declined" in reply


def test_instant_screen_intent_runs_when_confirmed(mem):
    screen = ScreenTool()
    reg = ToolRegistry()
    reg.register(screen)
    orch = _orch(mem, ScriptedProvider(["x"]), tools=reg,
                 instant_router=lambda t, n: match_instant(t, n), confirm_tool=lambda n, a: True)
    assert orch.run("open Safari on screen B", session_id="s") == "opened"
    assert screen.runs == [{"app": "Safari", "screen": "B"}]


def test_instant_falls_back_to_llm_when_tool_missing(mem):
    provider = ScriptedProvider(["llm answer"])
    orch = _orch(mem, provider, instant_router=lambda t, n: match_instant(t, n))
    assert orch.run("open Safari on screen B", session_id="s") == "llm answer"
    assert len(provider.calls) == 1


def test_no_router_means_every_turn_goes_to_model(mem):
    provider = ScriptedProvider(["model says"])
    orch = _orch(mem, provider)
    assert orch.run("what time is it", session_id="s") == "model says"
    assert len(provider.calls) == 1


# ---------------- decider ----------------
def test_rule_decider_small_talk_vs_tool():
    d = RuleDecider()
    assert d.decide("hello!").route == "chat"
    assert d.decide("search the web for weather").route == "tool"


def test_decider_chat_route_withholds_tools_from_model(mem):
    provider = ScriptedProvider(["hi back"])
    orch = _orch(mem, provider, decider=RuleDecider())
    reg = orch.tools
    reg.register(_NoopTool())
    orch.run("hello", session_id="s")
    assert provider.calls[0]["tool_names"] == []


def test_decider_tool_route_keeps_tools(mem):
    provider = ScriptedProvider(["ok"])
    reg = ToolRegistry()
    reg.register(_NoopTool())
    orch = _orch(mem, provider, tools=reg, decider=RuleDecider())
    orch.run("find my passport scan", session_id="s")
    assert provider.calls[0]["tool_names"] == ["noop"]


def test_model_decider_parses_one_word_and_fails_safe():
    assert ModelDecider(ScriptedProvider(["chat"])).decide("thanks").route == "chat"
    assert ModelDecider(ScriptedProvider(["Tool please"])).decide("x").route == "tool"

    class Boom(ScriptedProvider):
        def chat(self, *a, **k):
            raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        ModelDecider(Boom()).decide("x")  # the orchestrator, not the decider, catches this


def test_orchestrator_keeps_tools_when_decider_raises(mem):
    class BrokenDecider:
        def decide(self, text):
            raise RuntimeError("boom")

    provider = ScriptedProvider(["ok"])
    reg = ToolRegistry()
    reg.register(_NoopTool())
    orch = _orch(mem, provider, tools=reg, decider=BrokenDecider())
    assert orch.run("hello", session_id="s") == "ok"
    assert provider.calls[0]["tool_names"] == ["noop"]


class _NoopTool(Tool):
    def __init__(self):
        super().__init__(name="noop", description="d", parameters={"type": "object", "properties": {}})

    def run(self, **kwargs):
        return ToolResult(ok=True, output="")


# ---------------- latency clocks ----------------
def test_latency_recorder_with_fake_timer():
    timer = FakeTimer(step=0.01)
    rec = LatencyRecorder(timer=timer)
    with rec.stage("llm"):
        pass  # start=0.01, end=0.02 -> 0.01s
    assert rec.percentile("llm", 50) == pytest.approx(0.01)
    assert rec.summary()["llm"]["count"] == 1.0


def test_nearest_rank_percentiles():
    rec = LatencyRecorder(timer=lambda: 0.0)
    for v in [0.1, 0.2, 0.3, 0.4, 1.0]:
        rec.record("x", v)
    assert rec.percentile("x", 50) == pytest.approx(0.3)
    assert rec.percentile("x", 95) == pytest.approx(1.0)
    assert rec.percentile("missing", 50) is None


def test_orchestrator_records_stages(mem):
    rec = LatencyRecorder(timer=FakeTimer())
    provider = ScriptedProvider(["fine"])
    orch = _orch(mem, provider, latency=rec, instant_router=lambda t, n: match_instant(t, n))
    orch.run("what time is it", session_id="s")
    orch.run("tell me something", session_id="s")
    summary = rec.summary()
    assert summary["instant"]["count"] == 2.0
    assert summary["llm"]["count"] == 1.0


# ---------------- bench & settings ----------------
def test_bench_instant_paths_make_no_model_calls():
    from evals.bench import run_bench

    result = run_bench(n=3)
    rows = {r["scenario"]: r for r in result["rows"]}
    assert rows["instant: time"]["model_calls"] == 0
    assert rows["instant: math"]["model_calls"] == 0
    assert rows["llm: free-form chat (scripted)"]["model_calls"] == 3


def test_routing_settings_defaults_and_parsing():
    s = _dict_to_settings({})
    assert s.routing.instant is True and s.routing.decider == "off" and s.routing.latency is False
    s2 = _dict_to_settings({"routing": {"decider": "RULES", "latency": True, "instant": False}})
    assert s2.routing.decider == "rules" and s2.routing.latency is True and s2.routing.instant is False
