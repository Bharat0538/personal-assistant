"""Read-only calendar and mail tools over pluggable sources.

The sources are interfaces with NO write methods: the assistant can read events
and message summaries, never create, send, delete or move anything through
these tools. Output is untrusted (event titles and email text come from others),
so it is wrapped as data. Real sources would wrap existing read-only MCP
connectors; this module ships the interfaces and fakes only.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Protocol

from tools.registry import Tool, ToolRegistry, ToolResult


class CalendarSource(Protocol):
    def list_events(self, start: datetime, end: datetime) -> list[dict[str, Any]]: ...


class MailSource(Protocol):
    def search(self, query: str, limit: int) -> list[dict[str, Any]]: ...


class FakeCalendarSource:
    def __init__(self, events: list[dict[str, Any]] | None = None) -> None:
        self.events = list(events or [])  # each: {"start": iso, "title": str}

    def list_events(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        out = []
        for ev in self.events:
            s = datetime.fromisoformat(ev["start"])
            if start <= s < end:
                out.append(ev)
        return sorted(out, key=lambda e: e["start"])


class FakeMailSource:
    def __init__(self, messages: list[dict[str, Any]] | None = None) -> None:
        self.messages = list(messages or [])  # each: {"from": str, "subject": str}

    def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        q = query.lower()
        hits = [m for m in self.messages if q in (m.get("subject", "") + " " + m.get("from", "")).lower()]
        return hits[:limit]


class CalendarEventsTool(Tool):
    def __init__(self, source: CalendarSource, now_fn) -> None:
        self.source = source
        self.now_fn = now_fn
        super().__init__(
            name="calendar_events",
            description="List calendar events for the next 1-7 days (read-only).",
            parameters={
                "type": "object",
                "properties": {"days": {"type": "integer", "minimum": 1, "maximum": 7}},
                "additionalProperties": False,
            },
            untrusted_output=True,
        )

    def run(self, **kwargs: Any) -> ToolResult:
        days = kwargs.get("days", 1)
        if not isinstance(days, int) or not 1 <= days <= 7:
            return ToolResult(ok=False, error="days must be an integer 1-7")
        start = self.now_fn()
        events = self.source.list_events(start, start + timedelta(days=days))
        lines = [f"{e['start']} {e['title']}" for e in events] or ["No events."]
        return ToolResult(ok=True, output="\n".join(lines), data={"count": len(events)})


class MailSearchTool(Tool):
    def __init__(self, source: MailSource) -> None:
        self.source = source
        super().__init__(
            name="mail_search",
            description="Search email subjects and senders (read-only). Returns at most 10 results.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            untrusted_output=True,
        )

    def run(self, **kwargs: Any) -> ToolResult:
        query = str(kwargs.get("query", "")).strip()
        if not query:
            return ToolResult(ok=False, error="query is required")
        limit = kwargs.get("limit", 5)
        if not isinstance(limit, int) or not 1 <= limit <= 10:
            return ToolResult(ok=False, error="limit must be an integer 1-10")
        hits = self.source.search(query, limit)
        lines = [f"from {m.get('from', '?')}: {m.get('subject', '')}" for m in hits] or ["No messages."]
        return ToolResult(ok=True, output="\n".join(lines), data={"count": len(hits)})


def register_personal_sources(
    registry: ToolRegistry,
    *,
    calendar: CalendarSource | None = None,
    mail: MailSource | None = None,
    now_fn=None,
) -> None:
    """Register read-only tools only for sources that were explicitly supplied."""
    if calendar is not None:
        from datetime import datetime as _dt

        registry.register(CalendarEventsTool(calendar, now_fn or (lambda: _dt.now().astimezone())))
    if mail is not None:
        registry.register(MailSearchTool(mail))
