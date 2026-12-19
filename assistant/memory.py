"""Memory layer for the personal assistant.

Stores conversation history, sessions (with rolling summaries), user facts,
and token usage telemetry in a local SQLite database with WAL mode,
thread-safe access, and FTS5 full-text search.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_fts_query(query: str) -> str:
    """Convert arbitrary user input into a safe FTS5 MATCH expression."""
    tokens = re.findall(r"[^\s]+", query.strip())
    if not tokens:
        return ""
    quoted = ['"' + t.replace('"', '""') + '"' for t in tokens]
    return " ".join(quoted)


class Memory:
    """SQLite-backed conversation memory with WAL mode, FTS5, summaries, and usage log."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self._init_schema()

    def _configure_connection(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=10000;")
            self._conn.execute("PRAGMA foreign_keys=ON;")

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversations_session
                ON conversations(session_id, id)
                """
            )
            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS conversations_fts
                USING fts5(
                    content,
                    content='conversations',
                    content_rowid='id',
                    tokenize='porter unicode61'
                )
                """
            )
            cur.execute(
                """
                CREATE TRIGGER IF NOT EXISTS conversations_ai
                AFTER INSERT ON conversations BEGIN
                    INSERT INTO conversations_fts(rowid, content)
                    VALUES (new.id, new.content);
                END
                """
            )
            cur.execute(
                """
                CREATE TRIGGER IF NOT EXISTS conversations_ad
                AFTER DELETE ON conversations BEGIN
                    INSERT INTO conversations_fts(conversations_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                END
                """
            )
            cur.execute(
                """
                CREATE TRIGGER IF NOT EXISTS conversations_au
                AFTER UPDATE ON conversations BEGIN
                    INSERT INTO conversations_fts(conversations_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                    INSERT INTO conversations_fts(rowid, content)
                    VALUES (new.id, new.content);
                END
                """
            )
            # Backfill FTS index if upgrading an existing database
            cur.execute("SELECT COUNT(*) AS n FROM conversations")
            conv_count = cur.fetchone()["n"]
            if conv_count > 0:
                cur.execute("SELECT COUNT(*) AS n FROM conversations_fts")
                if cur.fetchone()["n"] == 0:
                    cur.execute(
                        "INSERT INTO conversations_fts(conversations_fts) VALUES('rebuild')"
                    )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS user_facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS archived_facts (
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    archived_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT,
                    summary TEXT DEFAULT '',
                    summarized_up_to_id INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            # Safe schema migration for pre-Phase-3 databases
            existing_cols = {
                r["name"] for r in cur.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "summary" not in existing_cols:
                cur.execute("ALTER TABLE sessions ADD COLUMN summary TEXT DEFAULT ''")
            if "summarized_up_to_id" not in existing_cols:
                cur.execute(
                    "ALTER TABLE sessions ADD COLUMN summarized_up_to_id INTEGER DEFAULT 0"
                )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    uncached_input INTEGER NOT NULL DEFAULT 0,
                    cache_write INTEGER NOT NULL DEFAULT 0,
                    cache_read INTEGER NOT NULL DEFAULT 0,
                    output INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_usage_session
                ON usage_log(session_id, id)
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------ #
    # Conversation history & FTS5 search
    # ------------------------------------------------------------------ #
    def add_message(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO conversations (session_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, role, content, _now_iso()),
            )
            self._conn.commit()
            self.upsert_session(session_id)

    def get_history(
        self, session_id: str, limit: int | None = None
    ) -> list[dict[str, str]]:
        with self._lock:
            cur = self._conn.cursor()
            if limit is not None:
                cur.execute(
                    "SELECT role, content, created_at FROM conversations "
                    "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                    (session_id, limit),
                )
                rows = cur.fetchall()
                rows.reverse()
            else:
                cur.execute(
                    "SELECT role, content, created_at FROM conversations "
                    "WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                )
                rows = cur.fetchall()
            return [{"role": r["role"], "content": r["content"]} for r in rows]

    def get_unsummarized_messages(self, session_id: str) -> list[dict[str, Any]]:
        """Return messages with id > sessions.summarized_up_to_id in chronological order."""
        with self._lock:
            _, up_to_id = self.get_session_summary(session_id)
            cur = self._conn.cursor()
            cur.execute(
                "SELECT id, role, content, created_at FROM conversations "
                "WHERE session_id = ? AND id > ? ORDER BY id ASC",
                (session_id, up_to_id),
            )
            return [dict(r) for r in cur.fetchall()]

    def search_history(
        self,
        query: str,
        session_id: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Full-text BM25 search over saved conversation messages."""
        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return []
        with self._lock:
            cur = self._conn.cursor()
            if session_id is not None:
                cur.execute(
                    """
                    SELECT c.id, c.session_id, c.role, c.content, c.created_at,
                           bm25(conversations_fts) AS rank
                    FROM conversations_fts
                    JOIN conversations c ON c.id = conversations_fts.rowid
                    WHERE conversations_fts MATCH ? AND c.session_id = ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_query, session_id, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT c.id, c.session_id, c.role, c.content, c.created_at,
                           bm25(conversations_fts) AS rank
                    FROM conversations_fts
                    JOIN conversations c ON c.id = conversations_fts.rowid
                    WHERE conversations_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_query, limit),
                )
            return [dict(r) for r in cur.fetchall()]

    def clear_history(self, session_id: str) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
            cur.execute(
                "UPDATE sessions SET summary = '', summarized_up_to_id = 0 WHERE session_id = ?",
                (session_id,),
            )
            self._conn.commit()

    # ------------------------------------------------------------------ #
    # Rolling session summaries
    # ------------------------------------------------------------------ #
    def get_session_summary(self, session_id: str) -> tuple[str, int]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT summary, summarized_up_to_id FROM sessions WHERE session_id = ?",
                (session_id,),
            )
            row = cur.fetchone()
            if not row:
                return "", 0
            return (row["summary"] or ""), int(row["summarized_up_to_id"] or 0)

    def update_session_summary(
        self, session_id: str, summary: str, summarized_up_to_id: int
    ) -> None:
        with self._lock:
            self.upsert_session(session_id)
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE sessions SET summary = ?, summarized_up_to_id = ?, updated_at = ? "
                "WHERE session_id = ?",
                (summary, summarized_up_to_id, _now_iso(), session_id),
            )
            self._conn.commit()

    # ------------------------------------------------------------------ #
    # User facts (key-value memory)
    # ------------------------------------------------------------------ #
    def set_fact(self, key: str, value: str) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO user_facts (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (key, value, _now_iso()),
            )
            self._conn.commit()

    def get_fact(self, key: str) -> str | None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT value FROM user_facts WHERE key = ?", (key,))
            row = cur.fetchone()
            return row["value"] if row else None

    def get_all_facts(self) -> dict[str, str]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT key, value FROM user_facts ORDER BY key ASC")
            return {r["key"]: r["value"] for r in cur.fetchall()}

    def remove_fact(self, key: str) -> bool:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM user_facts WHERE key = ?", (key,))
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------ #
    # Sessions
    # ------------------------------------------------------------------ #
    def upsert_session(self, session_id: str, title: str | None = None) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,))
            exists = cur.fetchone()
            now = _now_iso()
            if exists:
                if title is not None:
                    cur.execute(
                        "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                        (title, now, session_id),
                    )
                else:
                    cur.execute(
                        "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                        (now, session_id),
                    )
            else:
                cur.execute(
                    "INSERT INTO sessions (session_id, title, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (session_id, title or session_id, now, now),
                )
            self._conn.commit()

    def list_sessions(self) -> list[dict[str, str]]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT session_id, title, created_at, updated_at FROM sessions "
                "ORDER BY updated_at DESC"
            )
            return [dict(r) for r in cur.fetchall()]

    # ------------------------------------------------------------------ #
    # Token usage & cost telemetry
    # ------------------------------------------------------------------ #
    def record_usage(
        self,
        session_id: str,
        provider: str,
        model: str,
        *,
        uncached_input: int = 0,
        cache_write: int = 0,
        cache_read: int = 0,
        output: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO usage_log (
                    session_id, provider, model,
                    uncached_input, cache_write, cache_read, output,
                    cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    provider,
                    model,
                    int(uncached_input),
                    int(cache_write),
                    int(cache_read),
                    int(output),
                    float(cost_usd),
                    _now_iso(),
                ),
            )
            self._conn.commit()

    def get_usage_summary(self, session_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            cur = self._conn.cursor()
            if session_id is not None:
                cur.execute(
                    """
                    SELECT
                        COUNT(*) AS calls,
                        COALESCE(SUM(uncached_input), 0) AS uncached_input,
                        COALESCE(SUM(cache_write), 0) AS cache_write,
                        COALESCE(SUM(cache_read), 0) AS cache_read,
                        COALESCE(SUM(output), 0) AS output,
                        COALESCE(SUM(cost_usd), 0.0) AS cost_usd
                    FROM usage_log
                    WHERE session_id = ?
                    """,
                    (session_id,),
                )
            else:
                cur.execute(
                    """
                    SELECT
                        COUNT(*) AS calls,
                        COALESCE(SUM(uncached_input), 0) AS uncached_input,
                        COALESCE(SUM(cache_write), 0) AS cache_write,
                        COALESCE(SUM(cache_read), 0) AS cache_read,
                        COALESCE(SUM(output), 0) AS output,
                        COALESCE(SUM(cost_usd), 0.0) AS cost_usd
                    FROM usage_log
                    """
                )
            row = dict(cur.fetchone())
            row["total_tokens"] = (
                row["uncached_input"]
                + row["cache_write"]
                + row["cache_read"]
                + row["output"]
            )
            return row

    # ------------------------------------------------------------------ #
    # Context assembly for LLM
    # ------------------------------------------------------------------ #
    def get_context(
        self,
        session_id: str,
        max_history: int = 50,
        include_facts: bool = True,
    ) -> list[dict[str, str]]:
        """Build a message list suitable for sending to the LLM.

        Includes user facts, any rolling session summary, and recent
        unsummarized conversation history.
        """
        messages: list[dict[str, str]] = []
        if include_facts:
            facts = self.get_all_facts()
            if facts:
                fact_lines = "\n".join(f"- {k}: {v}" for k, v in facts.items())
                messages.append({
                    "role": "system",
                    "content": "You know the following facts about the user:\n" + fact_lines,
                })

        summary, up_to_id = self.get_session_summary(session_id)
        if summary:
            messages.append({
                "role": "system",
                "content": "Summary of earlier conversation:\n" + summary,
            })
            unsummarized = self.get_unsummarized_messages(session_id)
            recent = unsummarized[-max_history:] if max_history else unsummarized
            messages.extend({"role": m["role"], "content": m["content"]} for m in recent)
        else:
            messages.extend(self.get_history(session_id, limit=max_history))
        return messages

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
