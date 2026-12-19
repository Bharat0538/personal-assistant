"""Example plugin: adds 'time_now' and 'word_count' tools.

Drop any .py file in this directory that defines a
``register(registry)`` function to add new tools.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from tools.registry import Tool, ToolResult


class TimeNowTool(Tool):
    def __init__(self) -> None:
        super().__init__(
            name="time_now",
            description="Return the current local date and time.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        )

    def run(self, **kwargs: Any) -> ToolResult:
        now = datetime.now().astimezone()
        return ToolResult(ok=True, output=now.strftime("%A, %d %B %Y, %H:%M:%S %Z"))


class WordCountTool(Tool):
    def __init__(self) -> None:
        super().__init__(
            name="word_count",
            description="Count words and characters in the given text.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string", "description": "Text to count"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        )

    def run(self, **kwargs: Any) -> ToolResult:
        text = kwargs.get("text", "")
        words = len(text.split())
        return ToolResult(
            ok=True,
            output=f"{words} words, {len(text)} characters",
            data={"words": words, "characters": len(text)},
        )


def register(registry: Any) -> None:
    registry.register(TimeNowTool())
    registry.register(WordCountTool())
