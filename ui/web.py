"""Lightweight local Web UI (FastAPI + SSE streaming + single-file HTML).

Security defaults:
- Binds strictly to 127.0.0.1 (loopback only).
- Validates Origin header hostname on mutating endpoints to block cross-site CSRF.
- Runs gracefully with optional `fastapi` + `uvicorn` dependencies.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Iterator, Optional
from urllib.parse import urlparse

from assistant.orchestrator import Orchestrator
from config.settings import load_settings
from ui.cli import build_orchestrator, stop_proactive_runner, stop_reminder_scheduler

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_allowed_origin(origin: str | None) -> bool:
    """Return True if Origin is absent (same-origin/curl) or a loopback origin."""
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.scheme in {"http", "https"} and parsed.hostname in LOOPBACK_HOSTS


def is_allowed_host(host: str | None) -> bool:
    """Return True only for a loopback Host header (any port). Blocks DNS rebinding."""
    if not host:
        return False
    value = host.strip()
    if value.startswith("["):
        end = value.find("]")
        name = value[1:end] if end != -1 else ""
    elif value.count(":") == 1:
        name = value.split(":", 1)[0]
    else:
        name = value
    return name in LOOPBACK_HOSTS


SECURITY_HEADERS = {
    # Inline script and style are needed by the single-file page below.
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Format a Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_chat_sse(
    orch: Orchestrator, message: str, session_id: str = "default"
) -> Iterator[str]:
    """Yield SSE frames for one streamed chat turn."""
    chunks: list[str] = []

    def _on_delta(chunk: str) -> None:
        chunks.append(chunk)

    reply = orch.run_stream(message, session_id=session_id, on_text_delta=_on_delta)
    if chunks:
        for ch in chunks:
            yield format_sse_event("delta", {"text": ch})
    elif reply:
        yield format_sse_event("delta", {"text": reply})
    usage = orch.memory.get_usage_summary(session_id=session_id)
    yield format_sse_event("done", {"reply": reply, "usage": usage})


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Personal Assistant</title>
  <style>
    :root { --bg: #0f172a; --panel: #1e293b; --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
           background: var(--bg); color: var(--text); display: flex; height: 100vh; }
    aside { width: 260px; background: var(--panel); padding: 16px; border-right: 1px solid #334155;
            display: flex; flex-direction: column; gap: 12px; }
    main { flex: 1; display: flex; flex-direction: column; }
    header { padding: 14px 20px; border-bottom: 1px solid #334155; display: flex;
             justify-content: space-between; align-items: center; }
    #messages { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 12px; }
    .msg { max-width: 78%; padding: 12px 14px; border-radius: 10px; white-space: pre-wrap; line-height: 1.45; }
    .user { align-self: flex-end; background: #0284c7; }
    .assistant { align-self: flex-start; background: var(--panel); border: 1px solid #334155; }
    form { display: flex; gap: 10px; padding: 14px 20px; border-top: 1px solid #334155; }
    input, button { font: inherit; border-radius: 8px; border: 1px solid #334155; padding: 10px 12px; }
    input { flex: 1; background: var(--panel); color: var(--text); }
    button { background: var(--accent); color: #0f172a; font-weight: 600; cursor: pointer; border: none; }
    .muted { color: var(--muted); font-size: 0.85rem; }
  </style>
</head>
<body>
  <aside>
    <h3 style="margin:0">Personal Assistant</h3>
    <div class="muted" id="usage">Tokens: 0</div>
    <label class="muted">Session ID
      <input id="session" value="default" style="width:100%;margin-top:4px" />
    </label>
    <label class="muted">Search History (FTS5)
      <input id="search" placeholder="Search..." style="width:100%;margin-top:4px" />
    </label>
    <div id="search-results" class="muted" style="overflow-y:auto;flex:1"></div>
  </aside>
  <main>
    <header>
      <strong id="title">Local Chat</strong>
      <span class="muted">127.0.0.1 · Local-First</span>
    </header>
    <div id="messages"></div>
    <form id="chat-form">
      <input id="prompt" placeholder="Ask anything..." autocomplete="off" />
      <button type="submit">Send</button>
    </form>
  </main>
  <script>
    const messagesEl = document.getElementById('messages');
    const promptEl = document.getElementById('prompt');
    const sessionEl = document.getElementById('session');
    const usageEl = document.getElementById('usage');
    const searchEl = document.getElementById('search');
    const searchResEl = document.getElementById('search-results');

    function addBubble(role, text) {
      const div = document.createElement('div');
      div.className = 'msg ' + role;
      div.textContent = text;
      messagesEl.appendChild(div);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return div;
    }

    searchEl.addEventListener('keydown', async (e) => {
      if (e.key !== 'Enter') return;
      const q = searchEl.value.trim();
      if (!q) return;
      const res = await fetch('/api/search?q=' + encodeURIComponent(q));
      const data = await res.json();
      const results = data.results || [];
      searchResEl.textContent = '';
      if (!results.length) {
        searchResEl.textContent = 'No matches.';
        return;
      }
      for (const r of results) {
        const row = document.createElement('div');
        row.style.marginBottom = '6px';
        const tag = document.createElement('b');
        tag.textContent = '[' + r.session_id + ']';
        row.appendChild(tag);
        row.appendChild(document.createTextNode(' ' + r.content));
        searchResEl.appendChild(row);
      }
    });

    document.getElementById('chat-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const text = promptEl.value.trim();
      if (!text) return;
      promptEl.value = '';
      addBubble('user', text);
      const botEl = addBubble('assistant', '');

      const resp = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({message: text, session_id: sessionEl.value || 'default'})
      });
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        buf += decoder.decode(value, {stream: true});
        const frames = buf.split('\\n\\n');
        buf = frames.pop();
        for (const frame of frames) {
          const evLine = frame.split('\\n').find(l => l.startsWith('event:'));
          const dataLine = frame.split('\\n').find(l => l.startsWith('data:'));
          if (!dataLine) continue;
          const payload = JSON.parse(dataLine.slice(5).trim());
          if (evLine && evLine.includes('delta')) {
            botEl.textContent += payload.text || '';
          } else if (evLine && evLine.includes('done') && payload.usage) {
            usageEl.textContent = `Tokens: ${payload.usage.total_tokens} ($${payload.usage.cost_usd.toFixed(5)})`;
          }
        }
      }
    });
  </script>
</body>
</html>
"""


def create_web_app(orch: Orchestrator, settings: Any = None) -> Any:
    """Build a FastAPI application wired to the Orchestrator and Memory."""
    try:
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
    except ImportError as exc:  # pragma: no cover - optional dep
        raise ImportError(
            "FastAPI is required for the Web UI. Install it with: pip install 'fastapi>=0.115' 'uvicorn>=0.32'"
        ) from exc

    app = FastAPI(title="Personal Assistant (Local)")

    def _guard_origin(request: Request) -> None:
        if not is_allowed_origin(request.headers.get("origin")):
            raise HTTPException(status_code=403, detail="Cross-origin request blocked")

    @app.middleware("http")
    async def _security_middleware(request: Request, call_next: Any) -> Any:
        # Host check first: a rebinding page reaches us with a foreign Host header.
        if not is_allowed_host(request.headers.get("host")):
            response = JSONResponse({"detail": "Host not allowed"}, status_code=403)
        elif (request.url.path == "/api" or request.url.path.startswith("/api/")) and not (
            is_allowed_origin(request.headers.get("origin"))
        ):
            # Origin guard for every /api route, GET included.
            response = JSONResponse({"detail": "Cross-origin request blocked"}, status_code=403)
        else:
            response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers[name] = value
        return response

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    @app.get("/api/sessions")
    def list_sessions() -> dict[str, Any]:
        return {"sessions": orch.memory.list_sessions()}

    @app.get("/api/history/{session_id}")
    def get_history(session_id: str) -> dict[str, Any]:
        return {"session_id": session_id, "messages": orch.get_history(session_id)}

    @app.get("/api/search")
    def search(q: str = "", limit: int = 10) -> dict[str, Any]:
        bounded = max(1, min(limit, 50))
        return {"query": q, "results": orch.memory.search_history(q, limit=bounded)}

    @app.get("/api/facts")
    def facts() -> dict[str, Any]:
        return {"facts": orch.memory.get_all_facts()}

    @app.get("/api/usage/{session_id}")
    def usage(session_id: str) -> dict[str, Any]:
        return orch.memory.get_usage_summary(session_id=session_id)

    @app.post("/api/chat/stream")
    async def chat_stream(request: Request) -> StreamingResponse:
        _guard_origin(request)
        body = await request.json()
        message = str(body.get("message", "")).strip()
        session_id = str(body.get("session_id", "default")).strip() or "default"
        if not message:
            raise HTTPException(status_code=400, detail="message is required")
        return StreamingResponse(
            stream_chat_sse(orch, message, session_id=session_id),
            media_type="text/event-stream",
        )

    return app


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Personal Assistant Local Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    args = parser.parse_args(argv)

    if args.host not in LOOPBACK_HOSTS:
        print(
            "[security] Refusing to bind Web UI to non-loopback address without auth.",
            file=sys.stderr,
        )
        return 2

    settings = (
        load_settings(config_path=args.config)
        if args.config is not None
        else load_settings()
    )
    orch = build_orchestrator(settings)
    app = create_web_app(orch, settings)

    try:
        import uvicorn
    except ImportError:
        print("Install uvicorn to run the Web UI: pip install uvicorn", file=sys.stderr)
        return 1

    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        stop_reminder_scheduler(orch)
        stop_proactive_runner(orch)
        orch.memory.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
