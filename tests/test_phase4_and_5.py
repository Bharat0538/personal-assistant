"""Phase 4 & Phase 5 tests: MCP v2 host, reminders, Web UI SSE/CSRF, hybrid semantic memory, voice, and evals."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from assistant.memory import Memory
from assistant.orchestrator import Orchestrator
from assistant.llm import MockProvider
from assistant.semantic import (
    HashEmbeddingBackend,
    SemanticMemoryIndex,
    reconcile_facts,
    rrf_fuse,
)
from evals.run_evals import run_eval_suite
from plugins.mcp_host import McpHostManager, McpServerConfig
from tools.builtin import CalculatorTool
from tools.registry import ToolRegistry
from tools.reminders import (
    ReminderScheduler,
    ReminderStore,
    register_reminder_tools,
)
import ui.voice as voice
import ui.web as web


# --------------------------------------------------------------------------- #
# Phase 4: MCP v2 Host Bridge
# --------------------------------------------------------------------------- #
def test_mcp_host_manager_registers_filtered_namespaced_tools():
    closed = {"count": 0}

    class FakeMcpClient:
        def list_tools(self):
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="list_issues",
                        description="List GitHub issues",
                        input_schema={"type": "object", "properties": {"repo": {"type": "string"}}},
                    ),
                    SimpleNamespace(
                        name="delete_repo",
                        description="Delete a repo",
                        input_schema={"type": "object", "properties": {}},
                    ),
                ]
            )

        def call_tool(self, name, args):
            return SimpleNamespace(
                is_error=False,
                content=[SimpleNamespace(text=f"issues for {args.get('repo')}")],
            )

        def close(self):
            closed["count"] += 1

    cfg = McpServerConfig(
        name="github",
        transport="http",
        url="localhost:9000",
        allowed_tools=["list_issues"],
        requires_confirmation=True,
    )
    reg = ToolRegistry()
    with McpHostManager([cfg], client_factory=lambda _c: FakeMcpClient()) as host:
        registered = host.register_all(reg)
        assert registered == {"github": ["github__list_issues"]}
        assert reg.get("github__delete_repo") is None

        tool = reg.get("github__list_issues")
        assert tool is not None
        assert tool.untrusted_output is True
        assert tool.requires_confirmation is True

        res = reg.run("github__list_issues", repo="personal-assistant")
        assert res.ok
        assert "personal-assistant" in res.output

    assert closed["count"] == 1


def test_mcp_env_expansion_async_context_and_settings(monkeypatch):
    from config.settings import load_settings
    from plugins.mcp_host import resolve_env_vars

    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token_123")
    resolved = resolve_env_vars({"GITHUB_TOKEN": "${GITHUB_TOKEN}", "STATIC": "ok"})
    assert resolved == {"GITHUB_TOKEN": "ghp_test_token_123", "STATIC": "ok"}

    settings = load_settings()
    assert settings.mcp.enabled is True
    names = [s.name for s in settings.mcp.servers]
    assert "github-integrator" in names

    lifecycle = {"entered": 0, "exited": 0}

    class FakeAsyncCtxMcpClient:
        async def __aenter__(self):
            lifecycle["entered"] += 1
            return self

        async def __aexit__(self, exc_type, exc, tb):
            lifecycle["exited"] += 1

        async def list_tools(self):
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="list_repos",
                        description="List repositories",
                        inputSchema={"type": "object", "properties": {}},
                    )
                ]
            )

        async def call_tool(self, name, args):
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text="ok")])

    cfg = McpServerConfig(name="github-integrator", transport="stdio", command="python")
    reg = ToolRegistry()
    with McpHostManager([cfg], client_factory=lambda _c: FakeAsyncCtxMcpClient()) as host:
        registered = host.register_all(reg)
        assert registered == {"github-integrator": ["github-integrator__list_repos"]}
        assert reg.run("github-integrator__list_repos").output == "ok"

    assert lifecycle == {"entered": 1, "exited": 1}


# --------------------------------------------------------------------------- #
# Phase 4: Local Reminders & Scheduler
# --------------------------------------------------------------------------- #
def test_reminders_store_tools_and_scheduler(tmp_path):
    store = ReminderStore(tmp_path / "rem.db")
    reg = ToolRegistry()
    register_reminder_tools(reg, store)

    # Create a due reminder and a future reminder
    past_iso = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    r1 = reg.run("create_reminder", title="Standup", due_at=past_iso, message="Join call")
    assert r1.ok

    r2 = reg.run("create_reminder", title="Water plants", due_at="+2h")
    assert r2.ok

    listed = reg.run("list_reminders", status="pending")
    assert listed.ok and len(listed.data) == 2

    # Scheduler fires only the due reminder
    fired: list[dict] = []
    sched = ReminderScheduler(store, on_fire=fired.append)
    due = sched.check_once()
    assert len(due) == 1
    assert fired[0]["title"] == "Standup"

    # Cancel the remaining pending reminder
    cancel = reg.run("cancel_reminder", reminder_id=r2.data["id"])
    assert cancel.ok
    assert store.list(status="pending") == []
    store.close()


# --------------------------------------------------------------------------- #
# Phase 4: Local Web UI (Origin CSRF guard & SSE streaming)
# --------------------------------------------------------------------------- #
def test_web_ui_origin_guard_and_sse_stream(tmp_path):
    assert web.is_allowed_origin(None) is True
    assert web.is_allowed_origin("http://localhost:8000") is True
    assert web.is_allowed_origin("https://evil.example") is False

    mem = Memory(tmp_path / "web.db")
    reg = ToolRegistry()
    reg.register(CalculatorTool())
    orch = Orchestrator(
        provider=MockProvider(),
        memory=mem,
        tools=reg,
        system_prompt="Help.",
    )
    frames = list(web.stream_chat_sse(orch, "What is 3 * 7?", session_id="web1"))
    assert any("event: delta" in f for f in frames)
    done_frame = [f for f in frames if "event: done" in f][-1]
    data_line = [line for line in done_frame.splitlines() if line.startswith("data:")][0]
    payload = json.loads(data_line[5:].strip())
    assert payload["reply"] == "21"
    assert payload["usage"]["total_tokens"] > 0
    mem.close()


# --------------------------------------------------------------------------- #
# Phase 5: Hybrid Semantic Memory (FTS5 + Vector + RRF) & Fact Reconciliation
# --------------------------------------------------------------------------- #
def test_semantic_hybrid_search_and_fact_reconciliation(tmp_path):
    mem = Memory(tmp_path / "sem.db")
    mem.add_message("s1", "user", "We migrated the backend database to SQLite WAL mode")
    mem.add_message("s1", "user", "Remember to buy organic coffee beans tomorrow")

    idx = SemanticMemoryIndex(mem, backend=HashEmbeddingBackend(dim=64))
    indexed = idx.index_session("s1")
    assert indexed == 2

    hits = idx.hybrid_search("SQLite database WAL", session_id="s1", limit=2)
    assert len(hits) >= 1
    assert "SQLite WAL" in hits[0]["content"]
    assert "rrf_score" in hits[0]

    # RRF fusion directly
    fused = rrf_fuse([{"id": 1}, {"id": 2}], [{"id": 2}, {"id": 3}], k=60)
    assert fused[0]["id"] == 2  # ranked high in both lists

    # Mem0-style fact reconciliation
    counts = reconcile_facts(
        mem,
        [
            {"op": "ADD", "key": "city", "value": "Bengaluru"},
            {"op": "UPDATE", "key": "city", "value": "Bengaluru, India"},
            {"op": "ADD", "key": "temp", "value": "remove-me"},
            {"op": "DELETE", "key": "temp"},
            {"op": "NOOP", "key": "ignored"},
        ],
    )
    assert counts == {"ADD": 2, "UPDATE": 1, "DELETE": 1, "NOOP": 1}
    assert mem.get_all_facts() == {"city": "Bengaluru, India"}
    mem.close()


# --------------------------------------------------------------------------- #
# Phase 5: Modern Voice Engine Discovery & Behavioral Evals
# --------------------------------------------------------------------------- #
def test_voice_engine_discovery_returns_lists():
    assert isinstance(voice.list_tts_engines(), list)
    assert isinstance(voice.list_stt_engines(), list)


def test_behavioral_eval_suite_passes_offline():
    report = run_eval_suite()
    assert report["total"] >= 6
    assert report["passed"] == report["total"]
    assert report["pass_rate"] == 1.0
