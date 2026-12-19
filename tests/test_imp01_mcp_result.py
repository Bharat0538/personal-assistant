"""IMP-01: a successful MCP tool call must not crash the turn.

Uses the REAL ``mcp.types.CallToolResult`` so the test exercises the same
object shape that a live MCP client returns.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from assistant.llm import LLMProvider, LLMResponse
from assistant.memory import Memory
from assistant.orchestrator import Orchestrator
from plugins.mcp_host import McpHostManager, McpServerConfig
from tools.registry import ToolRegistry

mcp_types = pytest.importorskip("mcp.types")


class _ScriptedProvider(LLMProvider):
    def __init__(self, responses: list[LLMResponse]):
        super().__init__(model="scripted")
        self._responses = list(responses)
        self.seen_messages: list[list] = []

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=1024, stream=False):
        self.seen_messages.append(list(messages))
        return self._responses.pop(0)


class _RealResultClient:
    """Fake MCP client whose call_tool returns a real CallToolResult."""

    def list_tools(self):
        return SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name="echo",
                    description="Echo text back",
                    inputSchema={"type": "object", "properties": {}},
                )
            ]
        )

    def call_tool(self, name, args):
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text="hello from mcp")],
            is_error=False,
        )


def test_successful_real_call_tool_result_completes_turn(tmp_path):
    cfg = McpServerConfig(name="srv", requires_confirmation=False)
    provider = _ScriptedProvider(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "srv__echo", "arguments": "{}"},
                    }
                ],
            ),
            LLMResponse(content="The server said hello."),
        ]
    )
    memory = Memory(tmp_path / "mcp.db")
    reg = ToolRegistry()
    with McpHostManager([cfg], client_factory=lambda _c: _RealResultClient()) as host:
        host.register_all(reg)
        orch = Orchestrator(
            provider=provider, memory=memory, tools=reg, system_prompt="Base."
        )
        reply = orch.run("call the echo tool", session_id="s1")

    assert reply == "The server said hello."
    tool_msg = [m for m in provider.seen_messages[1] if m.role == "tool"][0]
    payload = json.loads(tool_msg.content)
    assert payload["ok"] is True
    assert "hello from mcp" in payload["output"]
    memory.close()
