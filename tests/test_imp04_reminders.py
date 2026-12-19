"""IMP-04: the reminder scheduler is built and started by build_orchestrator."""

from __future__ import annotations

from datetime import datetime, timezone

from tools.reminders import ReminderScheduler, ReminderStore

FAKE_NOW = datetime(2030, 1, 1, 9, 0, tzinfo=timezone.utc)


def test_due_reminder_fires_once_through_check_once(tmp_path):
    store = ReminderStore(tmp_path / "rem.db")
    created = store.create("Stretch", due_at=FAKE_NOW.isoformat(), message="move")
    fired: list[dict] = []
    sched = ReminderScheduler(store, on_fire=fired.append)

    first = sched.check_once(now=FAKE_NOW)
    second = sched.check_once(now=FAKE_NOW)

    assert [r["id"] for r in first] == [created["id"]]
    assert second == []
    assert len(fired) == 1
    rows = store.list(status="fired")
    assert [r["id"] for r in rows] == [created["id"]]
    assert rows[0]["status"] == "fired"
    store.close()


def test_build_orchestrator_attaches_and_can_stop_scheduler(tmp_path):
    from config.settings import _dict_to_settings
    from ui.cli import build_orchestrator

    s = _dict_to_settings(
        {
            "llm": {"provider": "mock", "model": "mock-model"},
            "memory": {"db_path": str(tmp_path / "orch.db")},
            "plugins": {"enabled": False},
            "mcp": {"enabled": False},
        }
    )
    orch = build_orchestrator(s)
    try:
        sched = getattr(orch, "_reminder_scheduler", None)
        assert isinstance(sched, ReminderScheduler)
        assert sched.store is not None
    finally:
        if getattr(orch, "_reminder_scheduler", None) is not None:
            orch._reminder_scheduler.stop()
        orch.memory.close()
