"""Nightly reflection: summarize the day, merge duplicate facts, expire stale
facts, and keep an "open loops" list (things the user asked for or left open).

Deterministic and model-free. `now` is injected so tests use a fake clock.
Run it from the CLI with `/reflect`; scheduling it nightly belongs to the
proactive engine.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

from assistant.memory import Memory

_OPEN_LOOP_RE = re.compile(
    r"(remind me|don'?t forget|todo|to do|need to|have to|follow up|\?\s*$)", re.IGNORECASE
)


def ensure_tables(memory: Memory) -> None:
    with memory._lock:
        cur = memory._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS daily_summaries (
                day TEXT PRIMARY KEY,
                summary TEXT NOT NULL,
                messages INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS open_loops (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                text TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open'
            )
            """
        )
        memory._conn.commit()


def _as_utc(now: datetime) -> datetime:
    return now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)


def list_open_loops(memory: Memory) -> list[dict[str, Any]]:
    ensure_tables(memory)
    with memory._lock:
        cur = memory._conn.cursor()
        cur.execute(
            "SELECT id, session_id, text, created_at FROM open_loops WHERE status = 'open' ORDER BY id"
        )
        return [dict(r) for r in cur.fetchall()]


def _norm_key(key: str) -> str:
    """Normalise a fact key for comparison: lowercase, letters and digits only."""
    return re.sub(r"[\W_]", "", key.lower())


def _merge_duplicate_facts(memory: Memory, now: datetime | None = None) -> list[str]:
    """Archive older facts whose value duplicates a newer fact, nothing is deleted.

    For each (case-insensitive) value, the most recently updated key is kept. An
    older fact is moved into `archived_facts` and removed from `user_facts` only
    when its key normalises to the same name as the kept key (e.g. `Home_City`
    vs `homecity`). Facts with distinct keys that merely share a value are left
    alone. Returns the archived keys.
    """
    archived_at = _as_utc(now or datetime.now(timezone.utc)).isoformat()
    with memory._lock:
        cur = memory._conn.cursor()
        cur.execute("SELECT key, value, updated_at FROM user_facts")
        rows = [dict(r) for r in cur.fetchall()]
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(r["value"].strip().lower(), []).append(r)
        archived: list[str] = []
        for members in groups.values():
            if len(members) < 2:
                continue
            members.sort(key=lambda r: r["updated_at"], reverse=True)
            kept_norm = _norm_key(members[0]["key"])
            for stale in members[1:]:
                if _norm_key(stale["key"]) != kept_norm:
                    continue
                cur.execute(
                    "INSERT INTO archived_facts (key, value, archived_at) VALUES (?, ?, ?)",
                    (stale["key"], stale["value"], archived_at),
                )
                cur.execute("DELETE FROM user_facts WHERE key = ?", (stale["key"],))
                archived.append(stale["key"])
        memory._conn.commit()
    return archived


def _expire_facts(memory: Memory, now: datetime, ttl_days: int) -> list[str]:
    if ttl_days <= 0:
        return []
    cutoff = (now - timedelta(days=ttl_days)).isoformat()
    with memory._lock:
        cur = memory._conn.cursor()
        cur.execute("SELECT key FROM user_facts WHERE updated_at < ?", (cutoff,))
        keys = [r["key"] for r in cur.fetchall()]
    return [k for k in keys if memory.remove_fact(k)]


def nightly_reflection(memory: Memory, now: datetime, *, ttl_days: int = 0) -> dict[str, Any]:
    ensure_tables(memory)
    now_utc = _as_utc(now)
    day = now_utc.date().isoformat()

    with memory._lock:
        cur = memory._conn.cursor()
        cur.execute(
            "SELECT id, session_id, role, content FROM conversations "
            "WHERE created_at LIKE ? ORDER BY id",
            (day + "%",),
        )
        todays = [dict(r) for r in cur.fetchall()]

    user_lines = [" ".join(m["content"].split())[:120] for m in todays if m["role"] == "user"]
    summary = "\n".join(f"- {line}" for line in user_lines[:10]) or "- (no user messages)"
    with memory._lock:
        cur = memory._conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO daily_summaries (day, summary, messages, created_at) "
            "VALUES (?, ?, ?, ?)",
            (day, summary, len(todays), now_utc.isoformat()),
        )
        new_loops = 0
        for m in todays:
            if m["role"] != "user" or not _OPEN_LOOP_RE.search(m["content"]):
                continue
            text = " ".join(m["content"].split())[:200]
            cur.execute(
                "INSERT OR IGNORE INTO open_loops (session_id, text, created_at) VALUES (?, ?, ?)",
                (m["session_id"], text, now_utc.isoformat()),
            )
            new_loops += cur.rowcount
        memory._conn.commit()

    return {
        "day": day,
        "messages": len(todays),
        "open_loops_added": new_loops,
        "facts_archived": _merge_duplicate_facts(memory, now_utc),
        "facts_expired": _expire_facts(memory, now_utc, ttl_days),
    }
