"""Model Context Protocol (MCP v2) Host Bridge for the personal assistant.

Adapts external MCP servers (Streamable HTTP or managed stdio) into the local
ToolRegistry under namespaced ``<server>__<tool>`` names, enforcing:
- Per-server tool allowlists / denylists (prevents schema/context bloat)
- Environment variable placeholder expansion (``${VAR}``) from ``os.environ``
- Untrusted-output tagging (all MCP outputs wrapped as untrusted data)
- Per-server HITL confirmation policy (MCP is not a security boundary)
- Clean async context teardown on close() to avoid orphaned stdio subprocesses
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from tools.registry import Tool, ToolRegistry, ToolResult

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def resolve_env_vars(env_map: dict[str, str]) -> dict[str, str]:
    """Expand ``${VAR}`` placeholders in an MCP server env dict using ``os.environ``."""
    resolved: dict[str, str] = {}
    for key, val in env_map.items():
        text = str(val)

        def _replace(match: re.Match[str]) -> str:
            return os.environ.get(match.group(1), "")

        expanded = _ENV_VAR_PATTERN.sub(_replace, text)
        if expanded or not _ENV_VAR_PATTERN.fullmatch(text):
            resolved[key] = expanded
    return resolved


@dataclass
class McpServerConfig:
    """Configuration for a single external MCP server."""

    name: str
    transport: str = "http"  # "http" (Streamable HTTP) | "stdio"
    url: str = ""
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    allowed_tools: list[str] = field(default_factory=list)
    blocked_tools: list[str] = field(default_factory=list)
    requires_confirmation: bool = True
    enabled: bool = True


class McpToolAdapter(Tool):
    """Wraps a remote/stdio MCP tool as a standard ToolRegistry Tool."""

    def __init__(
        self,
        server_name: str,
        remote_name: str,
        description: str,
        input_schema: dict[str, Any],
        invoker: Callable[[str, dict[str, Any]], ToolResult],
        *,
        requires_confirmation: bool = True,
    ) -> None:
        self.server_name = server_name
        self.remote_name = remote_name
        self._invoker = invoker
        super().__init__(
            name=f"{server_name}__{remote_name}",
            description=f"[MCP:{server_name}] {description}".strip(),
            parameters=input_schema or {"type": "object", "properties": {}},
            requires_confirmation=requires_confirmation,
            untrusted_output=True,
        )

    def run(self, **kwargs: Any) -> ToolResult:
        try:
            return self._invoker(self.remote_name, kwargs)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                ok=False,
                error=f"MCP tool '{self.name}' failed: {exc}",
            )


def _normalize_mcp_result(raw_result: Any) -> ToolResult:
    """Convert an MCP v2/v1 CallToolResult into a local ToolResult."""
    is_error = bool(
        getattr(raw_result, "is_error", getattr(raw_result, "isError", False))
    )
    content = getattr(raw_result, "content", None)
    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            text = getattr(item, "text", None)
            if text is None and isinstance(item, dict):
                text = item.get("text")
            if text is not None:
                parts.append(str(text))
            else:
                parts.append(json.dumps(item, default=str))
    elif content is not None:
        parts.append(str(content))
    else:
        parts.append(str(raw_result))

    text_out = "\n".join(p for p in parts if p)
    if is_error:
        return ToolResult(ok=False, error=text_out or "MCP tool returned an error")
    # Keep data JSON-safe: the raw CallToolResult is a pydantic object and
    # cannot be serialised into the LLM tool message.
    return ToolResult(ok=True, output=text_out, data=[p for p in parts if p] or None)


class McpHostManager:
    """Manages connections to configured MCP servers and registers filtered tools."""

    def __init__(
        self,
        servers: list[McpServerConfig] | None = None,
        *,
        client_factory: Callable[[McpServerConfig], Any] | None = None,
    ) -> None:
        self.servers = [s for s in (servers or []) if s.enabled]
        self._client_factory = client_factory
        self._active_clients: dict[str, Any] = {}
        self._entered_context_managers: dict[str, Any] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def _get_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop

    def _run_coro(self, coro: Any) -> Any:
        return self._get_loop().run_until_complete(coro)

    @staticmethod
    def _is_tool_permitted(cfg: McpServerConfig, tool_name: str) -> bool:
        if cfg.allowed_tools and tool_name not in cfg.allowed_tools:
            return False
        if cfg.blocked_tools and tool_name in cfg.blocked_tools:
            return False
        return True

    def _connect_default_client(self, cfg: McpServerConfig) -> Any:
        try:
            import mcp  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ImportError(
                "The 'mcp' package (>=2.0) is required to connect MCP servers. "
                "Install it with: pip install 'mcp>=2.0'"
            ) from exc

        if cfg.transport == "http":
            if not cfg.url:
                raise ValueError(f"MCP server '{cfg.name}' requires a 'url' for HTTP transport")
            from mcp.client import Client  # type: ignore[import-not-found]

            return Client(cfg.url)

        if cfg.transport == "stdio":
            if not cfg.command:
                raise ValueError(
                    f"MCP server '{cfg.name}' requires a 'command' for stdio transport"
                )
            from mcp.client import Client  # type: ignore[import-not-found]
            from mcp.client.stdio import StdioServerParameters  # type: ignore[import-not-found]

            expanded_env = resolve_env_vars(cfg.env) if cfg.env else {}
            params = StdioServerParameters(
                command=cfg.command,
                args=list(cfg.args),
                env=expanded_env or None,
            )
            return Client(params)

        raise ValueError(f"Unsupported MCP transport '{cfg.transport}' for '{cfg.name}'")

    def _activate_client(self, server_name: str, client: Any) -> Any:
        """Enter async context manager if supported (MCP v2 Client)."""
        aenter = getattr(client, "__aenter__", None)
        if callable(aenter):
            entered = self._run_coro(aenter())
            self._entered_context_managers[server_name] = client
            return entered if entered is not None else client
        return client

    def register_all(
        self,
        registry: ToolRegistry,
        *,
        on_error: Callable[[str, Exception], None] | None = None,
    ) -> dict[str, list[str]]:
        """Discover tools from all enabled servers and register allowed ones."""
        registered: dict[str, list[str]] = {}
        for cfg in self.servers:
            try:
                raw_client = (
                    self._client_factory(cfg)
                    if self._client_factory is not None
                    else self._connect_default_client(cfg)
                )
                client = self._activate_client(cfg.name, raw_client)
                self._active_clients[cfg.name] = client

                tools_resp = client.list_tools()
                if asyncio.iscoroutine(tools_resp):
                    tools_resp = self._run_coro(tools_resp)
                raw_tools = getattr(tools_resp, "tools", tools_resp) or []
            except Exception as exc:  # noqa: BLE001
                if on_error is not None:
                    on_error(cfg.name, exc)
                    continue
                raise

            server_names: list[str] = []
            for t in raw_tools:
                r_name = getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else "")
                if not r_name or not self._is_tool_permitted(cfg, r_name):
                    continue
                desc = getattr(t, "description", None) or (
                    t.get("description", "") if isinstance(t, dict) else ""
                )
                schema = (
                    getattr(t, "input_schema", None)
                    or getattr(t, "inputSchema", None)
                    or (t.get("input_schema") if isinstance(t, dict) else None)
                    or (t.get("inputSchema") if isinstance(t, dict) else None)
                    or {"type": "object", "properties": {}}
                )

                def _make_invoker(bound_client: Any) -> Callable[[str, dict[str, Any]], ToolResult]:
                    def _invoke(tool_name: str, args: dict[str, Any]) -> ToolResult:
                        res = bound_client.call_tool(tool_name, args)
                        if asyncio.iscoroutine(res):
                            res = self._run_coro(res)
                        return _normalize_mcp_result(res)

                    return _invoke

                adapter = McpToolAdapter(
                    server_name=cfg.name,
                    remote_name=r_name,
                    description=desc,
                    input_schema=schema,
                    invoker=_make_invoker(client),
                    requires_confirmation=cfg.requires_confirmation,
                )
                registry.register(adapter)
                server_names.append(adapter.name)
            registered[cfg.name] = server_names
        return registered

    def close(self) -> None:
        """Cleanly close all active MCP clients and the event loop."""
        for name, cm in list(self._entered_context_managers.items()):
            aexit = getattr(cm, "__aexit__", None)
            if callable(aexit):
                try:
                    self._run_coro(aexit(None, None, None))
                except Exception:  # noqa: BLE001
                    pass
            self._active_clients.pop(name, None)
        self._entered_context_managers.clear()

        for client in self._active_clients.values():
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if asyncio.iscoroutine(res):
                        self._run_coro(res)
                except Exception:  # noqa: BLE001
                    pass
        self._active_clients.clear()
        if self._loop is not None and not self._loop.is_closed():
            self._loop.close()
            self._loop = None

    def __enter__(self) -> "McpHostManager":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
