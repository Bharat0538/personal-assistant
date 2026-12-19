"""Tool registry for the personal assistant.

Tools are callable capabilities the assistant can use (calculator, web
search, filesystem access, system commands, etc.). Each tool declares a
JSON-schema-like signature so the LLM can decide when to call it, plus
security metadata (`requires_confirmation`, `untrusted_output`).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


_CLOSING_TAG_RE = re.compile(r"</untrusted_tool_output", re.IGNORECASE)


def wrap_untrusted(source: str, text: str) -> str:
    """Wrap text in one untrusted_tool_output block, neutralising any closing tag inside it."""
    # A literal closing tag in the content would end the wrapper early; escape it.
    body = _CLOSING_TAG_RE.sub("<\\\\/untrusted_tool_output", text)
    return f'<untrusted_tool_output tool="{source}">\n{body}\n</untrusted_tool_output>'


@dataclass
class ToolResult:
    """Result returned by executing a tool."""

    ok: bool
    output: str = ""
    error: str = ""
    data: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "data": self.data,
        }


class Tool(ABC):
    """Base class for all assistant tools."""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        *,
        requires_confirmation: bool = False,
        untrusted_output: bool = False,
    ):
        self.name = name
        self.description = description
        self.parameters = parameters  # JSON Schema for the arguments
        self.requires_confirmation = requires_confirmation
        self.untrusted_output = untrusted_output

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with the given arguments."""
        raise NotImplementedError

    def to_definition(self) -> dict[str, Any]:
        """Return the OpenAI/Anthropic-compatible tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registers and dispatches tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> bool:
        if name in self._tools:
            del self._tools[name]
            return True
        return False

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        return sorted(self._tools.keys())

    def definitions(self) -> list[dict[str, Any]]:
        """Return tool definitions suitable for LLM function calling."""
        return [t.to_definition() for t in self._tools.values()]

    def run(self, name: str, **kwargs: Any) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(ok=False, error=f"Unknown tool: {name}")
        try:
            return tool.run(**kwargs)
        except Exception as exc:  # noqa: BLE001 - surface to LLM as error
            return ToolResult(ok=False, error=str(exc))
