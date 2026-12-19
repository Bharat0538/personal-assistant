"""SQLite persistence for proactive anti-nag state and the trigger decision log.

Lives in the assistant's existing database (WAL mode, same lock pattern as
``assistant/memory.py``). The decision log stores rule id, event type, decision,
reason code and timestamp only. It never stores payload text, titles, senders or
paths (IMP-34).
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA_NAME = "proactive"
DECISION_LOG_KEEP = 1000

# Ordered migrations (IMP-08). Each entry is (target_version, statements).
_MIGRATIONS: list[tuple[int, list[str]]] = [
    (
        1,
        [
            """
            CREATE TABLE IF NOT EXISTS proactive_state (
                rule_id TEXT PRIMARY KEY,
                last_fired TEXT,
                fired_day TEXT NOT NULL DEFAULT '',
                fired_today INTEGER NOT NULL DEFAULT 0,
                dismiss_events TEXT NOT NULL DEFAULT '[]',
                suppressed_until TEXT,
                at_done TEXT NOT NULL DEFAULT '',
                enabled INTEGER NOT NULL DEFAULT 1,
                dismiss_explained INTEGER NOT NULL DEFAULT 0,
                mute_explained TEXT NOT NULL DEFAULT ''
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS proactive_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                decision TEXT NOT NULL,
                reason_code TEXT NOT NULL,
                ts TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_proactive_decisions_rule
            ON proactive_decisions(rule_id, id)
            """,
        ],
    ),
]


class ProactiveStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=10000;")
            self._migrate()

    def _migrate(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS proactive_schema_version "
            "(name TEXT PRIMARY KEY, version INTEGER NOT NULL)"
        )
        row = self._conn.execute(
            "SELECT version FROM proactive_schema_version WHERE name = ?", (SCHEMA_NAME,)
        ).fetchone()
        current = int(row["version"]) if row else 0
        for target, statements in _MIGRATIONS:
            if target <= current:
                continue
            for stmt in statements:
                self._conn.execute(stmt)
            self._conn.execute(
                "INSERT INTO proactive_schema_version (name, version) VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET version = excluded.version",
                (SCHEMA_NAME, target),
            )
        self._conn.commit()

    def load_state(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM proactive_state").fetchall()
            return {str(r["rule_id"]): dict(r) for r in rows}

    def save_state(self, rule_id: str, row: dict[str, Any]) -> None:
        cols = (
            "last_fired",
            "fired_day",
            "fired_today",
            "dismiss_events",
            "suppressed_until",
            "at_done",
            "enabled",
            "dismiss_explained",
            "mute_explained",
        )
        values = [row.get(c) for c in cols]
        placeholders = ",".join("?" for _ in cols)
        updates = ",".join(f"{c} = excluded.{c}" for c in cols)
        with self._lock:
            self._conn.execute(
                f"INSERT INTO proactive_state (rule_id, {','.join(cols)}) "
                f"VALUES (?, {placeholders}) "
                f"ON CONFLICT(rule_id) DO UPDATE SET {updates}",
                [rule_id, *values],
            )
            self._conn.commit()

    def log_decision(
        self, rule_id: str, event_type: str, decision: str, reason_code: str, ts: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO proactive_decisions "
                "(rule_id, event_type, decision, reason_code, ts) VALUES (?, ?, ?, ?, ?)",
                (rule_id, event_type, decision, reason_code, ts),
            )
            self._conn.execute(
                "DELETE FROM proactive_decisions WHERE id <= "
                "(SELECT MAX(id) FROM proactive_decisions) - ?",
                (DECISION_LOG_KEEP,),
            )
            self._conn.commit()

    def recent_decisions(self, limit: int = 20, rule_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if rule_id:
                rows = self._conn.execute(
                    "SELECT * FROM proactive_decisions WHERE rule_id = ? ORDER BY id DESC LIMIT ?",
                    (rule_id, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM proactive_decisions ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
