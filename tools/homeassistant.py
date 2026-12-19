"""Home Assistant tools (read state; call a small allow-list of services).

Two tools, deliberately split by risk:
- `ha_get_state`: read-only, output is untrusted (device names/attributes can be
  set by anyone on the network), so it is wrapped as untrusted data.
- `ha_call_service`: changes device state, so it requires HITL confirmation and
  is limited to an allow-list of domains. Locks, alarms, scripts and arbitrary
  service calls are not reachable from the assistant.

The client is an interface: `FakeHAClient` for tests, `HttpHAClient` for a real
instance. `HttpHAClient` only talks to loopback hosts unless `allow_remote=True`,
never follows redirects, ignores proxies, and never puts the token in an error.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol

from tools.registry import Tool, ToolRegistry, ToolResult

ALLOWED_DOMAINS = frozenset({"light", "switch", "fan", "media_player", "scene"})
_ENTITY_RE = re.compile(r"^[a-z_]+\.[a-z0-9_]+$")
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class HAClient(Protocol):
    def get_state(self, entity_id: str) -> dict[str, Any]: ...

    def call_service(self, domain: str, service: str, entity_id: str, data: dict[str, Any]) -> Any: ...


class FakeHAClient:
    def __init__(self, states: dict[str, dict[str, Any]] | None = None) -> None:
        self.states = dict(states or {})
        self.service_calls: list[tuple[str, str, str, dict[str, Any]]] = []

    def get_state(self, entity_id: str) -> dict[str, Any]:
        if entity_id not in self.states:
            raise KeyError(f"unknown entity {entity_id}")
        return self.states[entity_id]

    def call_service(self, domain: str, service: str, entity_id: str, data: dict[str, Any]) -> Any:
        self.service_calls.append((domain, service, entity_id, data))
        return [{"entity_id": entity_id, "state": "ok"}]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:  # noqa: D401
        return None


class HttpHAClient:
    def __init__(self, base_url: str, token: str, *, allow_remote: bool = False, timeout: float = 5.0) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Home Assistant URL must be http(s)://host[:port]")
        if parsed.hostname not in _LOOPBACK and not allow_remote:
            raise ValueError("Home Assistant host is not loopback; set allow_remote explicitly")
        self._base = base_url.rstrip("/")
        self._token = token
        self._timeout = timeout
        # No proxies, no redirects: the token must only ever reach the configured host.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)

    def _request(self, path: str, body: dict[str, Any] | None = None) -> Any:
        if not self._token:
            raise RuntimeError("Home Assistant token is not set in the environment")
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            self._base + path,
            data=data,
            method="POST" if body is not None else "GET",
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"},
        )
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
                return json.loads(resp.read().decode("utf-8") or "null")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Home Assistant returned HTTP {exc.code}") from None
        except (urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", None) or type(exc).__name__
            raise RuntimeError(f"Home Assistant unreachable: {reason}") from None

    def get_state(self, entity_id: str) -> dict[str, Any]:
        return self._request(f"/api/states/{entity_id}")

    def call_service(self, domain: str, service: str, entity_id: str, data: dict[str, Any]) -> Any:
        return self._request(f"/api/services/{domain}/{service}", {"entity_id": entity_id, **data})


def _valid_entity(entity_id: str) -> str | None:
    if not isinstance(entity_id, str) or not _ENTITY_RE.match(entity_id):
        return "entity_id must look like 'light.kitchen'"
    return None


class HAGetStateTool(Tool):
    def __init__(self, client: HAClient) -> None:
        self.client = client
        super().__init__(
            name="ha_get_state",
            description="Read the state of one Home Assistant entity (e.g. light.kitchen).",
            parameters={
                "type": "object",
                "properties": {"entity_id": {"type": "string"}},
                "required": ["entity_id"],
                "additionalProperties": False,
            },
            untrusted_output=True,
        )

    def run(self, **kwargs: Any) -> ToolResult:
        entity_id = kwargs.get("entity_id", "")
        err = _valid_entity(entity_id)
        if err:
            return ToolResult(ok=False, error=err)
        try:
            state = self.client.get_state(entity_id)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=str(exc))
        return ToolResult(
            ok=True,
            output=f"{entity_id} is {state.get('state', 'unknown')}",
            data={"entity_id": entity_id, "state": state.get("state")},
        )


class HACallServiceTool(Tool):
    def __init__(self, client: HAClient) -> None:
        self.client = client
        super().__init__(
            name="ha_call_service",
            description=(
                "Turn on/off or change a Home Assistant device. Allowed domains: "
                + ", ".join(sorted(ALLOWED_DOMAINS)) + "."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "service": {"type": "string", "enum": ["turn_on", "turn_off", "toggle"]},
                    "brightness_pct": {"type": "integer", "minimum": 0, "maximum": 100},
                },
                "required": ["entity_id", "service"],
                "additionalProperties": False,
            },
            requires_confirmation=True,
        )

    def run(self, **kwargs: Any) -> ToolResult:
        entity_id = kwargs.get("entity_id", "")
        service = kwargs.get("service", "")
        err = _valid_entity(entity_id)
        if err:
            return ToolResult(ok=False, error=err)
        domain = entity_id.split(".", 1)[0]
        if domain not in ALLOWED_DOMAINS:
            return ToolResult(ok=False, error=f"domain '{domain}' is not allowed for assistant control")
        if service not in {"turn_on", "turn_off", "toggle"}:
            return ToolResult(ok=False, error="unsupported service")
        data: dict[str, Any] = {}
        if "brightness_pct" in kwargs and kwargs["brightness_pct"] is not None:
            pct = kwargs["brightness_pct"]
            if not isinstance(pct, int) or not 0 <= pct <= 100:
                return ToolResult(ok=False, error="brightness_pct must be an integer 0-100")
            data["brightness_pct"] = pct
        try:
            self.client.call_service(domain, service, entity_id, data)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=str(exc))
        return ToolResult(ok=True, output=f"Sent {service} to {entity_id}")


def register_home_assistant(registry: ToolRegistry, client: HAClient) -> None:
    registry.register(HAGetStateTool(client))
    registry.register(HACallServiceTool(client))


def http_client_from_env(base_url: str, token_env: str = "HOME_ASSISTANT_TOKEN") -> HttpHAClient:
    """Build a client; the token is read from the environment and never logged."""
    return HttpHAClient(base_url, os.environ.get(token_env, ""))
