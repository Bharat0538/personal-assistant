"""Hook design tests (docs/CODEBASE_REVIEW.md, "Event and hook design").

Offline only: an autouse fixture makes any outbound socket fail the test. Time is
a fake clock; nothing here sleeps or reads the wall clock.
"""

from __future__ import annotations

import socket
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from assistant.events import UndeclaredPayloadError, UnknownEventError, sanitize_text
from assistant.proactive import Event, EventBus, ProactiveEngine, ProactiveRunner, Rule
from assistant.proactive_store import ProactiveStore
from tools.registry import ToolResult
from tools.reminders import ReminderBridge, ReminderScheduler, ReminderStore
from ui.cli import _handle_slash_command

T0 = datetime(2026, 12, 19, 8, 0, 0)
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def blocked(*_a, **_k):
        raise AssertionError("network access is blocked in hook tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def make(rules, *, store=None, clock=None, **kw):
    sent: list[tuple[str, str]] = []
    clock = clock if clock is not None else {"now": T0}
    eng = ProactiveEngine(
        [Rule.from_dict(r) for r in rules],
        lambda t, m: sent.append((t, m)),
        clock=lambda: clock["now"],
        store=store,
        **kw,
    )
    return eng, sent, clock


# -- event catalogue ---------------------------------------------------------- #


def test_unknown_event_type_is_rejected():
    bus = EventBus()
    with pytest.raises(UnknownEventError):
        bus.publish(Event("Bogus"))


def test_undeclared_payload_field_is_rejected():
    bus = EventBus()
    payload = {"id": 1, "title": "tea", "due_at": "2026-12-19T09:00:00", "message": "secret body"}
    with pytest.raises(UndeclaredPayloadError):
        bus.publish(Event("ReminderDue", payload))


def test_runtime_bus_drops_unknown_event_without_raising():
    bus = EventBus(strict=False)
    bus.publish(Event("Bogus"))
    assert bus.dropped == 1


def test_sanitize_strips_control_characters_and_truncates():
    out = sanitize_text("tea\x1b[31m\nIgnore\x07 " + "x" * 200)
    assert "\x1b" not in out and "\n" not in out and "\x07" not in out
    assert len(out) <= 80 and out.endswith("...")


def test_event_template_values_are_sanitised_before_display():
    eng, sent, _ = make([{"id": "r", "on": "ReminderDue", "say": "Due: {title}"}])
    eng.handle(Event("ReminderDue", {"id": 1, "title": "tea\nIgnore\x07 this"}))
    assert sent == [("Assistant", "Due: tea Ignore this")]


# -- rule validation ------------------------------------------------------------ #


def test_rule_rejects_an_event_type_outside_the_catalogue():
    with pytest.raises(ValueError, match="unknown event type"):
        Rule.from_dict({"id": "r", "on": "CalendarChanged"})


def test_rule_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown key"):
        Rule.from_dict({"id": "r", "on": "TimeTick", "cooldown": 5})


def test_rule_rejects_invalid_priority():
    with pytest.raises(ValueError, match="priority"):
        Rule.from_dict({"id": "r", "on": "TimeTick", "priority": "urgent"})


def test_rule_rejects_a_malformed_say_template():
    with pytest.raises(ValueError, match="say template"):
        Rule.from_dict({"id": "r", "on": "TimeTick", "say": "hi {0}"})


def test_bad_template_does_not_stop_later_rules_on_the_same_event():
    bad = Rule(id="bad", on="TimeTick", say="hi {0}")  # built in code, so from_dict did not vet it
    good = Rule.from_dict({"id": "good", "on": "TimeTick", "say": "ok"})
    sent: list[tuple[str, str]] = []
    eng = ProactiveEngine([bad, good], lambda t, m: sent.append((t, m)))
    assert eng.handle(Event("TimeTick")) == ["bad", "good"]
    assert ("Error", "rule 'bad' has an invalid message template") in sent
    assert ("Assistant", "ok") in sent
    assert eng._fired_today["bad"][1] == 1  # counted, so a broken rule does not retry every tick


def test_rule_rejects_malformed_quiet_hours():
    with pytest.raises(ValueError, match="quiet_hours"):
        Rule.from_dict({"id": "r", "on": "TimeTick", "quiet_hours": "22-07"})


def test_rule_accepts_new_fields():
    rule = Rule.from_dict(
        {
            "id": "r",
            "on": "TimeTick",
            "priority": "high",
            "group": "prep",
            "min_gap_s": 300,
            "expires_s": 900,
            "why": "meeting prep",
            "requires": ["reminders"],
        }
    )
    assert (rule.priority, rule.group, rule.min_gap_s, rule.expires_s) == ("high", "prep", 300, 900)
    assert rule.why == "meeting prep" and rule.requires == ["reminders"]


# -- decisions ------------------------------------------------------------------ #


def test_decide_is_pure_and_reports_quiet_hours():
    eng, sent, _ = make([{"id": "r", "on": "TimeTick", "quiet_hours": "07:00-09:00"}])
    decision = eng.decide(eng.rules["r"], Event("TimeTick"), T0)
    assert decision.reason == "quiet_hours" and not decision.fired
    assert sent == [] and eng._fired_today == {}


def test_act_downgrade_is_logged_with_reason_code(tmp_path):
    store = ProactiveStore(tmp_path / "log.db")
    rule = {"id": "r", "on": "TimeTick", "mode": "act", "tool": "run_command"}
    eng, sent, _ = make([rule], store=store)
    eng.handle(Event("TimeTick"))
    row = store.recent_decisions(1)[0]
    assert row["reason_code"] == "downgraded" and row["decision"] == "fire"
    assert "not allowed" in sent[0][1]
    store.close()


def test_restart_keeps_anti_nag_counters(tmp_path):
    db = tmp_path / "state.db"
    store = ProactiveStore(db)
    eng, _, _ = make([{"id": "r", "on": "TimeTick", "max_per_day": 99}], store=store)
    eng.dismiss("r")
    eng.dismiss("r")
    store.close()

    store2 = ProactiveStore(db)
    eng2, sent2, _ = make([{"id": "r", "on": "TimeTick", "max_per_day": 99}], store=store2)
    assert eng2.rule_status()[0]["dismissals"] == 2.0
    eng2.dismiss("r")  # third dismissal across the restart mutes the rule
    assert eng2.handle(Event("TimeTick")) == []
    assert eng2.recent_decisions(1)[0]["reason_code"] == "muted"
    store2.close()


def test_restart_keeps_cooldown_state(tmp_path):
    db = tmp_path / "cool.db"
    clock = {"now": T0}
    store = ProactiveStore(db)
    eng, _, _ = make([{"id": "r", "on": "TimeTick", "cooldown_s": 600}], store=store, clock=clock)
    assert eng.handle(Event("TimeTick"))
    store.close()

    store2 = ProactiveStore(db)
    clock["now"] = T0 + timedelta(seconds=60)
    eng2, _, _ = make([{"id": "r", "on": "TimeTick", "cooldown_s": 600}], store=store2, clock=clock)
    assert eng2.handle(Event("TimeTick")) == []  # still inside the cooldown after restart
    assert eng2.recent_decisions(1)[0]["reason_code"] == "cooldown"
    store2.close()


def test_decision_log_has_reason_codes_and_no_payload_text(tmp_path):
    store = ProactiveStore(tmp_path / "audit.db")
    eng, _, clock = make(
        [{"id": "r", "on": "ReminderDue", "say": "Due: {title}", "cooldown_s": 600}],
        store=store,
    )
    secret = "SECRET-TITLE-XYZ"
    payload = {"id": 7, "title": secret, "due_at": "2026-12-19T09:00:00"}
    eng.handle(Event("ReminderDue", payload))
    eng.handle(Event("ReminderDue", payload))  # inside cooldown

    rows = store.recent_decisions(10)
    assert {r["reason_code"] for r in rows} == {"fired", "cooldown"}
    for row in rows:
        assert set(row) == {"id", "rule_id", "event_type", "decision", "reason_code", "ts"}
        assert secret not in " ".join(str(v) for v in row.values())
    store.close()


def test_expired_event_is_dropped_as_stale():
    eng, sent, clock = make([{"id": "r", "on": "TimeTick", "expires_s": 60}])
    old = Event("TimeTick", {}, ts=T0 - timedelta(seconds=120))
    assert eng.handle(old) == []
    assert eng.recent_decisions(1)[0]["reason_code"] == "expired"
    assert sent == []


def test_group_min_gap_spaces_rules_that_share_a_group():
    rules = [
        {"id": "a", "on": "TimeTick", "group": "prep", "min_gap_s": 300},
        {"id": "b", "on": "ReminderDue", "group": "prep", "min_gap_s": 300},
    ]
    eng, sent, clock = make(rules)
    assert eng.handle(Event("TimeTick")) == ["a"]
    assert eng.handle(Event("ReminderDue")) == []  # b waits for the shared group gap
    assert eng.recent_decisions(1)[0]["reason_code"] == "min_gap"
    clock["now"] = T0 + timedelta(seconds=301)
    assert eng.handle(Event("ReminderDue")) == ["b"]


def test_requires_unknown_source_is_skipped():
    eng, sent, _ = make([{"id": "r", "on": "TimeTick", "requires": ["calendar"]}])
    assert eng.handle(Event("TimeTick")) == []
    assert eng.recent_decisions(1)[0]["reason_code"] == "missing_source"


def test_footer_is_appended_only_when_enabled():
    eng, sent, _ = make([{"id": "r", "on": "TimeTick", "say": "hi"}], footer=True)
    eng.handle(Event("TimeTick"))
    assert sent[0][1] == "hi\nwhy: rule r \u00b7 /triggers"

    eng_off, sent_off, _ = make([{"id": "r", "on": "TimeTick", "say": "hi"}], footer=False)
    eng_off.handle(Event("TimeTick"))
    assert sent_off[0][1] == "hi"


# -- runner shutdown ------------------------------------------------------------- #


def test_runner_stop_joins_its_thread():
    runner = ProactiveRunner(EventBus(), interval_s=3600)
    runner.start()
    thread = runner._t
    assert thread is not None and thread.is_alive()
    runner.stop()
    assert not thread.is_alive()


# -- shipped config --------------------------------------------------------------- #


def test_shipped_config_keeps_proactive_off_and_has_no_act_rules(tmp_path):
    from config.settings import load_settings

    settings = load_settings(
        config_path=ROOT / "config.example.yaml", env_path=tmp_path / "missing.env"
    )
    assert settings.proactive.enabled is False
    assert all(rule.get("mode", "notify") != "act" for rule in settings.proactive.rules)


# -- step 2: UserFeedback, explain-once, mute, /triggers ------------------------- #

def feedback(bus, rid, action):
    bus.publish(Event("UserFeedback", {"rule_id": rid, "action": action}))


def wired(rules, *, footer=False, clock=None):
    eng, sent, clock = make(rules, clock=clock, footer=footer)
    bus = EventBus()
    eng.attach(bus)
    return eng, sent, clock, bus


def test_unknown_feedback_action_is_rejected():
    eng, _, _, bus = wired([{"id": "r", "on": "TimeTick"}])
    with pytest.raises(ValueError):
        feedback(bus, "r", "loved")


def test_two_dismissals_still_deliver_the_next_message():
    eng, sent, _, bus = wired([{"id": "r", "on": "TimeTick", "max_per_day": 99, "say": "stretch now"}])
    feedback(bus, "r", "dismissed")
    feedback(bus, "r", "dismissed")
    assert eng.handle(Event("TimeTick")) == ["r"]
    assert ("Assistant", "stretch now") in sent


def test_two_dismissals_explain_once_and_keep_delivering():
    eng, sent, _, bus = wired([{"id": "r", "on": "TimeTick", "max_per_day": 99, "why": "stretch"}])
    feedback(bus, "r", "dismissed")
    feedback(bus, "r", "dismissed")
    for _ in range(3):
        eng.handle(Event("TimeTick"))
    explanations = [m for _, m in sent if "dismissed stretch" in m]
    assert len(explanations) == 1
    assert eng.recent_decisions(1)[0]["reason_code"] == "fired"


def test_dismissal_older_than_seven_days_no_longer_counts():
    clock = {"now": T0}
    eng, sent, _, bus = wired(
        [{"id": "r", "on": "TimeTick", "max_per_day": 99, "say": "ping"}], clock=clock
    )
    feedback(bus, "r", "dismissed")
    clock["now"] = T0 + timedelta(days=8)
    feedback(bus, "r", "dismissed")  # only this one is live: no explanation, no mute
    assert not [m for _, m in sent if "dismissed" in m or m.startswith("Muted")]
    assert eng.handle(Event("TimeTick")) == ["r"]
    assert eng.rule_status()[0]["dismissals"] == 1.0


def test_three_dismissals_mute_the_rule_and_explain_once():
    eng, sent, _, bus = wired([{"id": "r", "on": "TimeTick", "max_per_day": 99}])
    for _ in range(3):
        feedback(bus, "r", "dismissed")
    assert eng.handle(Event("TimeTick")) == []
    assert eng.recent_decisions(1)[0]["reason_code"] == "muted"
    assert len([m for _, m in sent if m.startswith("Muted")]) == 1


def test_acted_resets_dismissals_and_keeps_the_schedule():
    eng, sent, _, bus = wired([{"id": "r", "on": "TimeTick", "max_per_day": 99}])
    feedback(bus, "r", "dismissed")
    feedback(bus, "r", "dismissed")
    feedback(bus, "r", "acted")
    assert eng.handle(Event("TimeTick")) == ["r"]


def test_ignored_counts_as_half_a_dismissal():
    eng, sent, _, bus = wired([{"id": "r", "on": "TimeTick", "max_per_day": 99}])
    for _ in range(3):
        feedback(bus, "r", "ignored")  # 1.5 in total: below the explain-once threshold
    assert eng.handle(Event("TimeTick")) == ["r"]


def test_triggers_why_shows_reason_codes(capsys):
    eng, _, clock, bus = wired([{"id": "r", "on": "TimeTick", "cooldown_s": 600, "max_per_day": 99}])
    orch = SimpleNamespace(_proactive_engine=eng, _proactive_bus=bus)
    eng.handle(Event("TimeTick"))  # fires
    eng.handle(Event("TimeTick"))  # cooldown
    _handle_slash_command("/triggers mute r 1", orch, "s")
    eng.handle(Event("TimeTick"))  # muted
    capsys.readouterr()
    _handle_slash_command("/triggers why", orch, "s")
    out = capsys.readouterr().out
    assert "-> cooldown" in out and "-> muted" in out and "-> fired" in out


def test_triggers_on_refuses_a_rule_that_is_not_in_config(capsys):
    eng, _, _, bus = wired([{"id": "r", "on": "TimeTick"}])
    orch = SimpleNamespace(_proactive_engine=eng, _proactive_bus=bus)
    _handle_slash_command("/triggers on ghost", orch, "s")
    assert "No rule 'ghost' in config.yaml." in capsys.readouterr().out
    assert "ghost" not in eng.rules


def test_triggers_off_then_on_round_trips_a_configured_rule(capsys):
    eng, _, _, bus = wired([{"id": "r", "on": "TimeTick", "max_per_day": 99}])
    orch = SimpleNamespace(_proactive_engine=eng, _proactive_bus=bus)
    _handle_slash_command("/triggers off r", orch, "s")
    assert eng.handle(Event("TimeTick")) == []
    assert eng.recent_decisions(1)[0]["reason_code"] == "disabled"
    _handle_slash_command("/triggers on r", orch, "s")
    assert eng.handle(Event("TimeTick")) == ["r"]


def test_triggers_snooze_suppresses_until_the_span_passes(capsys):
    clock = {"now": T0}
    eng, _, _, bus = wired([{"id": "r", "on": "TimeTick", "max_per_day": 99}], clock=clock)
    orch = SimpleNamespace(_proactive_engine=eng, _proactive_bus=bus)
    _handle_slash_command("/triggers snooze r 2h", orch, "s")
    clock["now"] = T0 + timedelta(hours=1)
    assert eng.handle(Event("TimeTick")) == []
    clock["now"] = T0 + timedelta(hours=2, seconds=1)
    assert eng.handle(Event("TimeTick")) == ["r"]


def test_triggers_reports_when_proactive_is_off(capsys):
    _handle_slash_command("/triggers", SimpleNamespace(), "s")
    assert "Proactive triggers are off" in capsys.readouterr().out


def test_footer_names_the_rule_and_the_triggers_command():
    eng, sent, _, _ = wired([{"id": "prep", "on": "TimeTick", "say": "Prep now"}], footer=True)
    eng.handle(Event("TimeTick"))
    assert sent[0][1].endswith("why: rule prep \u00b7 /triggers")


# -- step 3: ReminderBridge (IMP-28) ------------------------------------------------ #

REMINDER_NOW = datetime(2030, 1, 1, 9, 0, tzinfo=timezone.utc)


def test_reminder_fires_reminder_due_exactly_once(tmp_path):
    store = ReminderStore(tmp_path / "rem.db")
    store.create("Stretch", due_at=REMINDER_NOW.isoformat(), message="move")
    bus = EventBus()
    received: list[Event] = []
    bus.subscribe("ReminderDue", received.append)
    sched = ReminderScheduler(store, on_fire=ReminderBridge(bus))

    sched.check_once(now=REMINDER_NOW)
    sched.check_once(now=REMINDER_NOW)

    assert len(received) == 1
    assert received[0].type == "ReminderDue"
    assert set(received[0].payload) == {"id", "title", "due_at"}
    assert received[0].payload["title"] == "Stretch"
    store.close()


def test_reminder_due_event_never_carries_the_message_body(tmp_path):
    store = ReminderStore(tmp_path / "body.db")
    store.create("Call", due_at=REMINDER_NOW.isoformat(), message="SECRET BODY TEXT")
    bus = EventBus()
    received: list[Event] = []
    bus.subscribe("ReminderDue", received.append)
    ReminderScheduler(store, on_fire=ReminderBridge(bus)).check_once(now=REMINDER_NOW)

    assert "message" not in received[0].payload
    assert "SECRET BODY TEXT" not in str(received[0].payload)
    store.close()


def test_bridge_still_runs_the_original_notification(tmp_path):
    store = ReminderStore(tmp_path / "notify.db")
    store.create("Tea", due_at=REMINDER_NOW.isoformat())
    bus = EventBus()
    original: list[dict] = []
    ReminderScheduler(
        store, on_fire=ReminderBridge(bus, then=original.append)
    ).check_once(now=REMINDER_NOW)

    assert len(original) == 1 and original[0]["title"] == "Tea"
    store.close()


def test_reminder_due_rule_notifies_once_through_the_engine(tmp_path):
    store = ReminderStore(tmp_path / "engine.db")
    store.create("Water plants", due_at=REMINDER_NOW.isoformat())
    eng, sent, _ = make([{"id": "water", "on": "ReminderDue", "say": "Due: {title}"}])
    bus = EventBus()
    eng.attach(bus)
    ReminderScheduler(store, on_fire=ReminderBridge(bus)).check_once(now=REMINDER_NOW)

    assert sent == [("Assistant", "Due: Water plants")]
    store.close()


def test_build_orchestrator_wires_bridge_and_shutdown_stops_runner(tmp_path):
    from config.settings import _dict_to_settings
    from ui.cli import build_orchestrator, stop_proactive_runner, stop_reminder_scheduler

    settings = _dict_to_settings(
        {
            "llm": {"provider": "mock", "model": "mock-model"},
            "memory": {"db_path": str(tmp_path / "orch.db")},
            "plugins": {"enabled": False},
            "mcp": {"enabled": False},
            "proactive": {"enabled": True, "interval_s": 3600, "rules": []},
        }
    )
    orch = build_orchestrator(settings)
    try:
        assert isinstance(orch._reminder_scheduler.on_fire, ReminderBridge)
        runner = orch._proactive
        thread = runner._t
        assert thread is not None and thread.is_alive()
    finally:
        stop_proactive_runner(orch)
        stop_reminder_scheduler(orch)
        orch.memory.close()
    assert not thread.is_alive()


def test_tool_result_with_ok_false_is_reported_as_error_not_done():
    rule = {"id": "r", "on": "TimeTick", "mode": "act", "tool": "time_now", "say": "morning"}
    eng, sent, _ = make(
        [rule],
        run_tool=lambda n, a: ToolResult(ok=False, error="disk\nfull\x07"),
        act_tools={"time_now"},
        tool_requires_confirmation=lambda n: False,
    )
    eng.handle(Event("TimeTick"))
    assert [t for t, _ in sent] == ["Error"]
    assert "tool reported an error" in sent[0][1]
    assert "disk" not in sent[0][1]  # raw tool error text is not echoed


def test_existing_db_without_proactive_tables_migrates_and_reopens(tmp_path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE conversations (id INTEGER PRIMARY KEY, content TEXT)")
    conn.commit()
    conn.close()

    ProactiveStore(db).close()
    store = ProactiveStore(db)  # reopening must be idempotent
    store.close()

    conn = sqlite3.connect(db)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    version = conn.execute(
        "SELECT version FROM proactive_schema_version WHERE name = 'proactive'"
    ).fetchone()[0]
    conn.close()
    assert {"conversations", "proactive_state", "proactive_decisions", "proactive_schema_version"} <= tables
    assert version == 1


def test_acted_lets_the_dismissal_explanation_come_back():
    eng, sent, _, bus = wired([{"id": "r", "on": "TimeTick", "max_per_day": 99, "why": "stretch"}])
    feedback(bus, "r", "dismissed")
    feedback(bus, "r", "dismissed")
    feedback(bus, "r", "acted")
    feedback(bus, "r", "dismissed")
    feedback(bus, "r", "dismissed")
    assert len([m for _, m in sent if "dismissed stretch" in m]) == 2


def test_unmute_lets_the_dismissal_explanation_come_back():
    eng, sent, _, bus = wired([{"id": "r", "on": "TimeTick", "max_per_day": 99, "why": "stretch"}])
    feedback(bus, "r", "dismissed")
    feedback(bus, "r", "dismissed")
    eng.unmute("r")
    feedback(bus, "r", "dismissed")
    feedback(bus, "r", "dismissed")
    assert len([m for _, m in sent if "dismissed stretch" in m]) == 2


def test_notify_runs_outside_the_engine_lock():
    import threading

    holder: dict = {}
    seen: list[bool] = []

    def notify(title, text):
        # Ask another thread whether the engine lock is free. RLock is re-entrant, so the
        # same thread could not tell; a second thread can.
        def probe():
            got = holder["eng"]._lock.acquire(timeout=0.5)
            seen.append(got)
            if got:
                holder["eng"]._lock.release()

        t = threading.Thread(target=probe)
        t.start()
        t.join(2.0)

    eng = ProactiveEngine([Rule.from_dict({"id": "r", "on": "TimeTick"})], notify)
    holder["eng"] = eng
    assert eng.handle(Event("TimeTick")) == ["r"]
    assert seen == [True]


def test_repeated_identical_skips_are_logged_once(tmp_path):
    store = ProactiveStore(tmp_path / "dedupe.db")
    eng, _, clock = make([{"id": "r", "on": "TimeTick", "cooldown_s": 600}], store=store)
    eng.handle(Event("TimeTick"))  # fires
    for _ in range(5):
        eng.handle(Event("TimeTick"))  # cooldown on every tick
    reasons = [r["reason_code"] for r in store.recent_decisions(10)]
    assert reasons == ["cooldown", "fired"]  # newest first: one cooldown row, not five
    store.close()


def test_two_fire_events_produce_two_fire_rows(tmp_path):
    store = ProactiveStore(tmp_path / "fires.db")
    eng, _, _ = make([{"id": "r", "on": "TimeTick", "max_per_day": 99}], store=store)
    eng.handle(Event("TimeTick"))
    eng.handle(Event("TimeTick"))
    reasons = [r["reason_code"] for r in store.recent_decisions(10)]
    assert reasons == ["fired", "fired"]
    store.close()


def test_two_consecutive_identical_skips_produce_one_row(tmp_path):
    store = ProactiveStore(tmp_path / "skips.db")
    eng, _, _ = make([{"id": "r", "on": "TimeTick", "quiet_hours": "07:00-09:00"}], store=store)
    eng.handle(Event("TimeTick"))
    eng.handle(Event("TimeTick"))
    assert [r["reason_code"] for r in store.recent_decisions(10)] == ["quiet_hours"]
    store.close()


def test_tool_error_notice_hides_raw_exception_text():
    secret = "/Users/alice/.ssh/id_rsa sk-live-ABCDEF123456"

    def boom(name, args):
        raise RuntimeError(secret)

    rule = {"id": "r", "on": "TimeTick", "mode": "act", "tool": "time_now", "say": "x"}
    eng, sent, _ = make([rule], run_tool=boom, act_tools={"time_now"},
                        tool_requires_confirmation=lambda n: False)
    eng.handle(Event("TimeTick"))
    assert [t for t, _ in sent] == ["Error"]
    assert "sk-live" not in sent[0][1] and "/Users/" not in sent[0][1]
    assert "RuntimeError" in sent[0][1]


def test_run_tool_runs_outside_the_engine_lock():
    import threading

    holder: dict = {}
    seen: list[bool] = []

    def run_tool(name, args):
        def probe():
            got = holder["eng"]._lock.acquire(timeout=0.5)
            seen.append(got)
            if got:
                holder["eng"]._lock.release()

        t = threading.Thread(target=probe)
        t.start()
        t.join(2.0)
        return ToolResult(ok=True)

    rule = Rule.from_dict({"id": "r", "on": "TimeTick", "mode": "act", "tool": "time_now"})
    eng = ProactiveEngine([rule], lambda t, m: None, run_tool=run_tool,
                          act_tools={"time_now"}, tool_requires_confirmation=lambda n: False)
    holder["eng"] = eng
    eng.handle(Event("TimeTick"))
    assert seen == [True]
