"""Local SQLite-backed reminders & proactive notification scheduler.

Stores reminders in the assistant's SQLite database (WAL mode) and exposes
three built-in tools (`create_reminder`, `list_reminders`, `cancel_reminder`).
Dispatches notifications on macOS via `terminal-notifier` (falling back to
`osascript`) or a custom callback, using APScheduler v3 when installed or a
lightweight daemon polling thread otherwise.
"""

from __future__ import annotations

import platform
import shutil
import sqlite3
import subprocess
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from assistant.proactive import Event, EventBus
from tools.registry import Tool, ToolRegistry, ToolResult


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _parse_due_at(due_at: str) -> datetime:
    """Parse an ISO-8601 timestamp or relative offset like '+15m', '+2h', '+1d'."""
    text = due_at.strip()
    if text.startswith("+") and len(text) >= 3:
        unit = text[-1].lower()
        amount = float(text[1:-1])
        delta_map = {
            "s": timedelta(seconds=amount),
            "m": timedelta(minutes=amount),
            "h": timedelta(hours=amount),
            "d": timedelta(days=amount),
        }
        if unit in delta_map:
            return _now_utc() + delta_map[unit]
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


_OSASCRIPT_NOTIFY = (
    "on run argv\n"
    "display notification (item 1 of argv) with title (item 2 of argv)\n"
    "end run"
)


def send_desktop_notification(title: str, message: str) -> bool:
    """Send a local desktop notification (macOS terminal-notifier -> osascript)."""
    if platform.system() == "Darwin":
        if shutil.which("terminal-notifier"):
            subprocess.run(
                ["terminal-notifier", "-title", title, "-message", message],
                shell=False,
                check=False,
                timeout=10,
            )
            return True
        if shutil.which("osascript"):
            # title/message go in as argv items, never interpolated into the script,
            # so quotes, backslashes or newlines cannot break out of the AppleScript.
            subprocess.run(
                ["osascript", "-e", _OSASCRIPT_NOTIFY, message, title],
                shell=False,
                check=False,
                timeout=10,
            )
            return True
    return False


class ReminderStore:
    """SQLite-backed reminder persistence."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=10000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL DEFAULT '',
                    due_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    fired_at TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_reminders_status_due
                ON reminders(status, due_at)
                """
            )
            self._conn.commit()

    def create(self, title: str, due_at: str, message: str = "") -> dict[str, Any]:
        due_dt = _parse_due_at(due_at)
        now_iso = _now_utc().isoformat()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO reminders (title, message, due_at, status, created_at) "
                "VALUES (?, ?, ?, 'pending', ?)",
                (title.strip(), message.strip(), due_dt.isoformat(), now_iso),
            )
            self._conn.commit()
            rid = cur.lastrowid
            cur.execute("SELECT * FROM reminders WHERE id = ?", (rid,))
            return dict(cur.fetchone())

    def list(self, status: str | None = "pending") -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.cursor()
            if status:
                cur.execute(
                    "SELECT * FROM reminders WHERE status = ? ORDER BY due_at ASC",
                    (status,),
                )
            else:
                cur.execute("SELECT * FROM reminders ORDER BY due_at ASC")
            return [dict(r) for r in cur.fetchall()]

    def cancel(self, reminder_id: int) -> bool:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE reminders SET status = 'cancelled' "
                "WHERE id = ? AND status = 'pending'",
                (int(reminder_id),),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def pop_due(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Atomically mark and return pending reminders whose due_at <= now."""
        now_iso = (now or _now_utc()).astimezone(timezone.utc).isoformat()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM reminders WHERE status = 'pending' AND due_at <= ? "
                "ORDER BY due_at ASC",
                (now_iso,),
            )
            due = [dict(r) for r in cur.fetchall()]
            if due:
                ids = [r["id"] for r in due]
                placeholders = ",".join("?" for _ in ids)
                cur.execute(
                    f"UPDATE reminders SET status = 'fired', fired_at = ? "
                    f"WHERE id IN ({placeholders})",
                    [now_iso, *ids],
                )
                self._conn.commit()
            return due

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class ReminderScheduler:
    """In-process reminder poller (APScheduler v3 if available, else daemon thread)."""

    def __init__(
        self,
        store: ReminderStore,
        *,
        on_fire: Callable[[dict[str, Any]], None] | None = None,
        poll_interval_seconds: float = 30.0,
    ) -> None:
        self.store = store
        self.on_fire = on_fire or (
            lambda r: send_desktop_notification(
                f"Reminder: {r['title']}", r.get("message") or r["title"]
            )
        )
        self.poll_interval_seconds = poll_interval_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._apscheduler: Any = None

    def check_once(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Check and fire any due reminders immediately (deterministic for tests)."""
        due = self.store.pop_due(now=now)
        for item in due:
            try:
                self.on_fire(item)
            except Exception:  # noqa: BLE001
                pass
        return due

    def start(self) -> None:
        if self._thread is not None or self._apscheduler is not None:
            return
        try:
            from apscheduler.schedulers.background import BackgroundScheduler  # type: ignore[import-not-found]

            sched = BackgroundScheduler(daemon=True)
            sched.add_job(
                self.check_once,
                "interval",
                seconds=self.poll_interval_seconds,
                id="assistant_reminders_poll",
                replace_existing=True,
            )
            sched.start()
            self._apscheduler = sched
            return
        except ImportError:
            pass

        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(self.poll_interval_seconds):
                self.check_once()

        self._thread = threading.Thread(target=_loop, daemon=True, name="reminder-poller")
        self._thread.start()

    def stop(self) -> None:
        if self._apscheduler is not None:
            try:
                self._apscheduler.shutdown(wait=False)
            except Exception:  # noqa: BLE001
                pass
            self._apscheduler = None
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=2.0)
            self._thread = None


class ReminderBridge:
    """IMP-28: publish ``ReminderDue`` on the proactive bus for each fired reminder.

    The event carries id, title and due_at only; the message body is never copied.
    The original ``on_fire`` callable still runs, so reminders notify the same way
    whether or not any ``ReminderDue`` rule exists.
    """

    def __init__(
        self,
        bus: EventBus,
        then: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.bus = bus
        self.then = then

    def __call__(self, record: dict[str, Any]) -> None:
        try:
            self.bus.publish(
                Event(
                    "ReminderDue",
                    {
                        "id": int(record["id"]),
                        "title": str(record.get("title", "")),
                        "due_at": str(record.get("due_at", "")),
                    },
                )
            )
        finally:
            if self.then is not None:
                self.then(record)


class CreateReminderTool(Tool):
    def __init__(self, store: ReminderStore) -> None:
        self.store = store
        super().__init__(
            name="create_reminder",
            description=(
                "Create a local reminder. `due_at` accepts ISO-8601 timestamps "
                "(e.g. '2026-12-20T09:00:00Z') or relative offsets ('+15m', '+2h', '+1d')."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short reminder title"},
                    "due_at": {
                        "type": "string",
                        "description": "ISO-8601 time or relative offset like '+30m'",
                    },
                    "message": {
                        "type": "string",
                        "description": "Optional extra details",
                    },
                },
                "required": ["title", "due_at"],
                "additionalProperties": False,
            },
        )

    def run(self, **kwargs: Any) -> ToolResult:
        title = str(kwargs.get("title", "")).strip()
        due_at = str(kwargs.get("due_at", "")).strip()
        message = str(kwargs.get("message", "")).strip()
        if not title or not due_at:
            return ToolResult(ok=False, error="Both 'title' and 'due_at' are required")
        try:
            rec = self.store.create(title=title, due_at=due_at, message=message)
            return ToolResult(
                ok=True,
                output=f"Reminder #{rec['id']} scheduled for {rec['due_at']}: {rec['title']}",
                data=rec,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=f"Invalid reminder time: {exc}")


class ListRemindersTool(Tool):
    def __init__(self, store: ReminderStore) -> None:
        self.store = store
        super().__init__(
            name="list_reminders",
            description="List saved local reminders (defaults to pending).",
            parameters={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["pending", "fired", "cancelled", "all"],
                        "description": "Filter by reminder status",
                    }
                },
                "additionalProperties": False,
            },
        )

    def run(self, **kwargs: Any) -> ToolResult:
        status = kwargs.get("status", "pending")
        rows = self.store.list(status=None if status == "all" else status)
        if not rows:
            return ToolResult(ok=True, output="No matching reminders.", data=[])
        lines = [
            f"#{r['id']} [{r['status']}] {r['due_at']} — {r['title']}"
            for r in rows
        ]
        return ToolResult(ok=True, output="\n".join(lines), data=rows)


class CancelReminderTool(Tool):
    def __init__(self, store: ReminderStore) -> None:
        self.store = store
        super().__init__(
            name="cancel_reminder",
            description="Cancel a pending reminder by its numeric ID.",
            parameters={
                "type": "object",
                "properties": {
                    "reminder_id": {
                        "type": "integer",
                        "description": "Numeric ID of the reminder to cancel",
                    }
                },
                "required": ["reminder_id"],
                "additionalProperties": False,
            },
        )

    def run(self, **kwargs: Any) -> ToolResult:
        rid = kwargs.get("reminder_id")
        if rid is None:
            return ToolResult(ok=False, error="reminder_id is required")
        ok = self.store.cancel(int(rid))
        if not ok:
            return ToolResult(ok=False, error=f"No pending reminder found with ID {rid}")
        return ToolResult(ok=True, output=f"Cancelled reminder #{rid}", data={"id": int(rid)})


def register_reminder_tools(registry: ToolRegistry, store: ReminderStore) -> None:
    """Register all local reminder tools on a ToolRegistry."""
    registry.register(CreateReminderTool(store))
    registry.register(ListRemindersTool(store))
    registry.register(CancelReminderTool(store))
