"""Expose the assistant's tools as an MCP server (stdio, JSON-RPC 2.0).

Other agents can call the assistant's tools through the same registry and the
same safety rules as the CLI:
- tools with `requires_confirmation` are hidden from `tools/list` and refused in
  `tools/call`. There is no way for an MCP client to approve a HITL prompt, so
  side-effecting tools stay CLI-only unless `allow_confirmed=True` is passed in code.
- untrusted tool output is wrapped in <untrusted_tool_output> tags, as in the CLI.
- an identical repeated call is refused (loop guard), as in the orchestrator.

No `mcp` SDK dependency: the handful of methods used here is implemented directly.
Start with `python main.py --mcp-server`. Nothing is written to stdout except protocol messages.
"""

from __future__ import annotations

import json
from typing import Any, TextIO

from tools.registry import ToolRegistry, wrap_untrusted

PROTOCOL_VERSION = "2024-11-05"

# Tools that are never exposed over MCP, even with allow_confirmed=True. run_command
# executes host commands with no HITL prompt available to an MCP client.
MCP_DENIED_TOOLS = frozenset({"run_command"})


class McpServer:
    def __init__(
        self,
        registry: ToolRegistry,
        *,
        allow_confirmed: bool = False,
        name: str = "personal-assistant",
        version: str = "0.1.0",
    ) -> None:
        self.registry = registry
        self.allow_confirmed = allow_confirmed
        self.name = name
        self.version = version
        self._seen: set[tuple[str, str]] = set()

    def _exposed(self, tool: Any) -> bool:
        if tool.name in MCP_DENIED_TOOLS:
            return False
        return self.allow_confirmed or not tool.requires_confirmation

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Handle one JSON-RPC message. Returns a response, or None for notifications."""
        method = msg.get("method")
        req_id = msg.get("id")
        is_notification = "id" not in msg
        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.name, "version": self.version},
                }
            elif method == "notifications/initialized" or is_notification:
                return None
            elif method == "tools/list":
                result = {"tools": self._list_tools()}
            elif method == "tools/call":
                result = self._call_tool(msg.get("params") or {})
            elif method == "ping":
                result = {}
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}
        except Exception as exc:  # noqa: BLE001 - protocol errors must not crash the server
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": type(exc).__name__}}
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _list_tools(self) -> list[dict[str, Any]]:
        out = []
        for name in self.registry.list_tools():
            tool = self.registry.get(name)
            if tool is None or not self._exposed(tool):
                continue
            out.append({"name": name, "description": tool.description, "inputSchema": tool.parameters})
        return out

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}
        tool = self.registry.get(name)
        if tool is None or not self._exposed(tool):
            return _text_result(f"Tool '{name}' is not available over MCP.", is_error=True)
        sig = (name, json.dumps(args, sort_keys=True))
        if sig in self._seen:
            return _text_result(f"Repeated identical call to '{name}' blocked to prevent a tool loop.", is_error=True)
        self._seen.add(sig)
        res = self.registry.run(name, **args)
        if not res.ok:
            err = res.error or "error"
            if tool.untrusted_output:
                err = wrap_untrusted(name, err)
            return _text_result(err, is_error=True)
        if tool.untrusted_output:
            # Untrusted tools expose only wrapped output, never raw data.
            text = wrap_untrusted(name, res.output) if res.output else ""
        else:
            text = res.output or json.dumps(res.data, default=str)
        return _text_result(text, is_error=False)


def _text_result(text: str, *, is_error: bool) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def serve_stdio(server: McpServer, stdin: TextIO, stdout: TextIO) -> None:
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                raise ValueError("not an object")
        except ValueError:
            resp: dict[str, Any] | None = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            resp = server.handle(msg)
        if resp is not None:
            stdout.write(json.dumps(resp) + "\n")
            stdout.flush()
