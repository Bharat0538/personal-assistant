"""IMP-03: Web UI hardening (Host check, /api origin guard, headers, search clamp, DOM rendering)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import ui.web as web

pytest.importorskip("fastapi")
testclient = pytest.importorskip("fastapi.testclient")


class _FakeMemory:
    def __init__(self):
        self.limits: list[int] = []

    def list_sessions(self):
        return []

    def get_all_facts(self):
        return []

    def get_usage_summary(self, session_id=None):
        return {"total_tokens": 0, "cost_usd": 0.0}

    def search_history(self, query, session_id=None, limit=10):
        self.limits.append(limit)
        return [{"session_id": "s", "content": "<img src=x onerror=alert(1)>"}]


def _client():
    memory = _FakeMemory()
    orch = SimpleNamespace(memory=memory, get_history=lambda sid: [])
    app = web.create_web_app(orch)
    # Host must be a loopback name, otherwise the new Host guard rejects it.
    return testclient.TestClient(app, base_url="http://127.0.0.1:8766"), memory


def test_foreign_host_header_is_rejected():
    client, _ = _client()
    resp = client.get("/", headers={"Host": "evil.example"})
    assert resp.status_code == 403


def test_loopback_host_variants_are_accepted():
    client, _ = _client()
    for host in ("127.0.0.1:8766", "localhost:8766", "localhost", "[::1]:8766"):
        assert client.get("/", headers={"Host": host}).status_code == 200, host


def test_api_routes_reject_cross_origin_get():
    client, _ = _client()
    resp = client.get("/api/facts", headers={"Origin": "https://evil.example"})
    assert resp.status_code == 403


def test_security_headers_are_set():
    client, _ = _client()
    resp = client.get("/")
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert "script-src 'self' 'unsafe-inline'" in resp.headers["content-security-policy"]


def test_index_has_no_innerhtml_in_search_path():
    assert "innerHTML" not in web.INDEX_HTML
    assert "searchResEl.textContent" in web.INDEX_HTML or "createElement" in web.INDEX_HTML


def test_search_limit_is_clamped():
    client, memory = _client()
    resp = client.get("/api/search", params={"q": "hello", "limit": 100000})
    assert resp.status_code == 200
    assert memory.limits[-1] == 50
    client.get("/api/search", params={"q": "hello", "limit": -5})
    assert memory.limits[-1] == 1
