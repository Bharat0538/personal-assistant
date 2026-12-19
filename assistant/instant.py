"""Instant intents: answer trivial requests locally, with no LLM round trip.

Matched before any model call: the time, today's date, plain arithmetic, and
"open <app> on screen <s>". Read-only intents return text directly. The screen
intent returns a *tool call*, which the orchestrator runs through the normal
HITL confirmation gate, so instant routing never bypasses a safety check.

`match_instant` is pure: it takes `now` explicitly, so tests use a fixed clock.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from tools.builtin import CalculatorTool

_TIME_RE = re.compile(r"^\s*(what(?:'s| is) the time|what time is it|the time|time)\s*\??\s*$", re.I)
_DATE_RE = re.compile(
    r"^\s*(what(?:'s| is) (?:the |today's )?date|what day is (?:it|today)|what(?:'s| is) today(?:'s date)?)\s*\??\s*$",
    re.I,
)
_MATH_RE = re.compile(
    r"^\s*(?:what(?:'s| is)|calculate|compute)?\s*(\(?\d[\d\s\.\+\-\*/\(\)%]*\d\)?)\s*[\?=]?\s*$",
    re.I,
)
_SCREEN_RE = re.compile(
    r"^\s*open\s+(?P<app>[A-Za-z][\w .-]{0,40}?)\s+on\s+screen\s+(?P<screen>[\w-]{1,20})\s*$",
    re.I,
)


@dataclass
class InstantResult:
    intent: str
    text: str = ""
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)


def match_instant(text: str, now: datetime, *, calculator: CalculatorTool | None = None) -> InstantResult | None:
    if _TIME_RE.match(text):
        return InstantResult("time", text=f"It's {now.strftime('%H:%M')}.")
    if _DATE_RE.match(text):
        return InstantResult("date", text=f"Today is {now.strftime('%Y-%m-%d (%A)')}.")
    m = _MATH_RE.match(text)
    if m and re.search(r"[\+\-\*/%]", m.group(1)):
        expr = m.group(1).strip()
        result = (calculator or CalculatorTool()).run(expression=expr)
        if result.ok and result.output:
            return InstantResult("math", text=f"{expr} = {result.output}")
        return None  # let the model handle anything the calculator rejects
    s = _SCREEN_RE.match(text)
    if s:
        return InstantResult(
            "screen",
            tool="open_on_screen",
            args={"app": s.group("app").strip(), "screen": s.group("screen")},
        )
    return None
