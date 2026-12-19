from datetime import datetime, timedelta

import pytest

from assistant.proactive import (
    Event,
    EventBus,
    ProactiveEngine,
    Rule,
    in_quiet_hours,
)

T0 = datetime(2026, 12, 19, 8, 0, 0)


def make(rules, **kw):
    sent = []
    clock = {"now": T0}
    eng = ProactiveEngine(
        [Rule.from_dict(r) for r in rules],
        lambda t, m: sent.append((t, m)),
        clock=lambda: clock["now"],
        **kw,
    )
    return eng, sent, clock


def test_quiet_hours_wrap_midnight():
    assert in_quiet_hours("22:00-07:00", datetime(2026, 1, 1, 23, 0))
    assert in_quiet_hours("22:00-07:00", datetime(2026, 1, 1, 6, 59))
    assert not in_quiet_hours("22:00-07:00", datetime(2026, 1, 1, 7, 0))


def test_default_mode_is_notify_and_template():
    eng, sent, _ = make([{"id": "r", "on": "ReminderDue", "say": "Due: {title}"}])
    assert eng.handle(Event("ReminderDue", {"title": "tea"})) == ["r"]
    assert sent == [("Assistant", "Due: tea")]


def test_at_rule_fires_once_per_day():
    eng, sent, clock = make([{"id": "d", "on": "TimeTick", "at": "08:30", "say": "digest"}])
    assert eng.handle(Event("TimeTick")) == []  # 08:00 < 08:30
    clock["now"] = T0 + timedelta(minutes=45)
    assert eng.handle(Event("TimeTick")) == ["d"]
    clock["now"] += timedelta(minutes=30)
    assert eng.handle(Event("TimeTick")) == []
    clock["now"] += timedelta(days=1)
    assert eng.handle(Event("TimeTick")) == ["d"]


def test_cooldown_and_daily_cap():
    eng, sent, clock = make(
        [{"id": "r", "on": "TimeTick", "cooldown_s": 60, "max_per_day": 2}]
    )
    assert eng.handle(Event("TimeTick"))
    assert not eng.handle(Event("TimeTick"))  # cooldown
    clock["now"] += timedelta(seconds=61)
    assert eng.handle(Event("TimeTick"))
    clock["now"] += timedelta(seconds=61)
    assert not eng.handle(Event("TimeTick"))  # cap of 2 reached


def test_quiet_hours_suppress():
    eng, sent, clock = make([{"id": "r", "on": "TimeTick", "quiet_hours": "07:00-09:00"}])
    assert not eng.handle(Event("TimeTick"))
    assert sent == []


def test_dismissals_suppress_rule():
    eng, sent, clock = make([{"id": "r", "on": "TimeTick", "max_per_day": 99}])
    for _ in range(3):
        eng.dismiss("r")
    assert not eng.handle(Event("TimeTick"))
    clock["now"] += timedelta(days=8)
    assert eng.handle(Event("TimeTick"))


def test_match_filter():
    eng, _, _ = make([{"id": "r", "on": "ReminderDue", "match": {"title": "a.txt"}}])
    assert not eng.handle(Event("ReminderDue", {"title": "b.txt"}))
    assert eng.handle(Event("ReminderDue", {"title": "a.txt"}))


def test_ask_mode_queues_pending():
    eng, sent, _ = make([{"id": "r", "on": "TimeTick", "mode": "ask", "say": "ok?"}])
    eng.handle(Event("TimeTick"))
    assert eng.pending_asks == [{"rule": "r", "text": "ok?"}]
    assert sent[0][0] == "Question"


def test_act_runs_only_allowlisted_unconfirmed_tool():
    ran = []
    rule = {"id": "r", "on": "TimeTick", "mode": "act", "tool": "time_now", "say": "x"}
    eng, sent, _ = make(
        [rule],
        run_tool=lambda n, a: ran.append(n),
        act_tools={"time_now"},
        tool_requires_confirmation=lambda n: False,
    )
    eng.handle(Event("TimeTick"))
    assert ran == ["time_now"]


@pytest.mark.parametrize(
    "kw",
    [
        {},  # no run_tool at all
        {"run_tool": lambda n, a: None, "act_tools": set()},  # not allow-listed
        {  # allow-listed but requires confirmation -> must NOT run
            "run_tool": lambda n, a: (_ for _ in ()).throw(AssertionError("ran")),
            "act_tools": {"run_command"},
            "tool_requires_confirmation": lambda n: True,
        },
    ],
)
def test_act_downgrades_to_notify(kw):
    eng, sent, _ = make([{"id": "r", "on": "TimeTick", "mode": "act", "tool": "run_command"}], **kw)
    eng.handle(Event("TimeTick"))
    assert sent and sent[0][0] == "Assistant" and "not allowed" in sent[0][1]


def test_bus_isolates_handler_errors_and_attaches():
    eng, sent, _ = make([{"id": "r", "on": "TimeTick"}])
    bus = EventBus()
    bus.subscribe("TimeTick", lambda e: 1 / 0)  # declared type: publish validates it first
    eng.attach(bus)
    bus.publish(Event("TimeTick"))
    assert len(sent) == 1


def test_invalid_rule_rejected():
    with pytest.raises(ValueError):
        Rule.from_dict({"id": "r", "on": "TimeTick", "mode": "bogus"})
    with pytest.raises(ValueError):
        Rule.from_dict({"on": "TimeTick"})


def test_config_parses_and_off_by_default():
    from config.settings import _dict_to_settings

    assert _dict_to_settings({}).proactive.enabled is False
    s = _dict_to_settings({"proactive": {"enabled": True, "rules": [{"id": "a", "on": "TimeTick"}]}})
    assert s.proactive.enabled and s.proactive.rules[0]["id"] == "a"


def test_raising_act_tool_notifies_and_still_counts_the_firing():
    def boom(name, args):
        raise RuntimeError("tool exploded")

    rule = {"id": "r", "on": "TimeTick", "mode": "act", "tool": "time_now", "say": "morning"}
    eng, sent, clock = make(
        [rule],
        run_tool=boom,
        act_tools={"time_now"},
        tool_requires_confirmation=lambda n: False,
    )
    eng.handle(Event("TimeTick"))  # must not raise
    assert any(t == "Error" for t, _ in sent)  # the Error notice is sent
    assert not any("tool exploded" in m for _, m in sent)  # raw exception text is not echoed
    assert eng._fired_today["r"][1] == 1
    assert eng._last_fired["r"] == T0
    # The failing rule is counted, so the daily cap applies instead of retrying forever.
    eng.handle(Event("TimeTick"))
    assert eng._fired_today["r"][1] == 2
