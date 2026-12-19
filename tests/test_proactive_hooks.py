"""Hook design tests (docs/CODEBASE_REVIEW.md, "Event and hook design").

Offline only: an autouse fixture makes any outbound socket fail the test. Time is
a fake clock; nothing here sleeps or reads the wall clock.
"""

from __future__ import annotations

import socket
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from assistant.events import UndeclaredPayloadError, UnknownEventError, sanitize_text
from assistant.proactive import Event, EventBus, ProactiveEngine, ProactiveRunner, Rule
from assistant.proactive_store import ProactiveStore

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


def test_rule_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown key"):
        Rule.from_dict({"id": "r", "on": "E", "cooldown": 5})


def test_rule_rejects_invalid_priority():
    with pytest.raises(ValueError, match="priority"):
        Rule.from_dict({"id": "r", "on": "E", "priority": "urgent"})


def test_rule_rejects_malformed_quiet_hours():
    with pytest.raises(ValueError, match="quiet_hours"):
        Rule.from_dict({"id": "r", "on": "E", "quiet_hours": "22-07"})


def test_rule_accepts_new_fields():
    rule = Rule.from_dict(
        {
            "id": "r",
            "on": "E",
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
    eng, sent, _ = make([{"id": "r", "on": "E", "quiet_hours": "07:00-09:00"}])
    decision = eng.decide(eng.rules["r"], Event("E"), T0)
    assert decision.reason == "quiet_hours" and not decision.fired
    assert sent == [] and eng._fired_today == {}


def test_act_downgrade_is_logged_with_reason_code(tmp_path):
    store = ProactiveStore(tmp_path / "log.db")
    rule = {"id": "r", "on": "E", "mode": "act", "tool": "run_command"}
    eng, sent, _ = make([rule], store=store)
    eng.handle(Event("E"))
    row = store.recent_decisions(1)[0]
    assert row["reason_code"] == "downgraded" and row["decision"] == "fire"
    assert "not allowed" in sent[0][1]
    store.close()


def test_restart_keeps_anti_nag_counters(tmp_path):
    db = tmp_path / "state.db"
    store = ProactiveStore(db)
    eng, _, _ = make([{"id": "r", "on": "E", "max_per_day": 99}], store=store)
    eng.dismiss("r")
    eng.dismiss("r")
    store.close()

    store2 = ProactiveStore(db)
    eng2, sent2, _ = make([{"id": "r", "on": "E", "max_per_day": 99}], store=store2)
    assert eng2._dismissals["r"] == 2
    eng2.dismiss("r")  # third dismissal across the restart mutes the rule
    assert eng2.handle(Event("E")) == []
    assert eng2.recent_decisions(1)[0]["reason_code"] == "muted"
    store2.close()


def test_restart_keeps_cooldown_state(tmp_path):
    db = tmp_path / "cool.db"
    clock = {"now": T0}
    store = ProactiveStore(db)
    eng, _, _ = make([{"id": "r", "on": "E", "cooldown_s": 600}], store=store, clock=clock)
    assert eng.handle(Event("E"))
    store.close()

    store2 = ProactiveStore(db)
    clock["now"] = T0 + timedelta(seconds=60)
    eng2, _, _ = make([{"id": "r", "on": "E", "cooldown_s": 600}], store=store2, clock=clock)
    assert eng2.handle(Event("E")) == []  # still inside the cooldown after restart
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
    eng, sent, clock = make([{"id": "r", "on": "E", "expires_s": 60}])
    old = Event("E", {}, ts=T0 - timedelta(seconds=120))
    assert eng.handle(old) == []
    assert eng.recent_decisions(1)[0]["reason_code"] == "expired"
    assert sent == []


def test_group_min_gap_spaces_rules_that_share_a_group():
    rules = [
        {"id": "a", "on": "E", "group": "prep", "min_gap_s": 300},
        {"id": "b", "on": "F", "group": "prep", "min_gap_s": 300},
    ]
    eng, sent, clock = make(rules)
    assert eng.handle(Event("E")) == ["a"]
    assert eng.handle(Event("F")) == []  # b waits for the shared group gap
    assert eng.recent_decisions(1)[0]["reason_code"] == "min_gap"
    clock["now"] = T0 + timedelta(seconds=301)
    assert eng.handle(Event("F")) == ["b"]


def test_requires_unknown_source_is_skipped():
    eng, sent, _ = make([{"id": "r", "on": "E", "requires": ["calendar"]}])
    assert eng.handle(Event("E")) == []
    assert eng.recent_decisions(1)[0]["reason_code"] == "missing_source"


def test_footer_is_appended_only_when_enabled():
    eng, sent, _ = make([{"id": "r", "on": "E", "say": "hi"}], footer=True)
    eng.handle(Event("E"))
    assert sent[0][1] == "hi\nwhy: rule r \u00b7 /triggers"

    eng_off, sent_off, _ = make([{"id": "r", "on": "E", "say": "hi"}], footer=False)
    eng_off.handle(Event("E"))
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
