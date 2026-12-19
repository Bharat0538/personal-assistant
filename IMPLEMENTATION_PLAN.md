# Implementation Plan — Personal Assistant

This document translates the architecture and R&D in [PROJECT_PLAN.md](PROJECT_PLAN.md)
into an actionable, phased engineering plan with concrete file changes,
acceptance criteria, and verification tests.

**Status: All 5 phases implemented and verified (102 pytest tests + 6/6 behavioral evals passing).**

---

## Phase 1 — Security Hardening & Critical Bug Fixes *(Completed)*

- [x] **1.1 Harden `SystemCommandTool` (`tools/builtin.py`)** — Replaced `shell=True` with `shlex.split` + `shell=False`, blocked shell metacharacters, scrubbed subprocess `env` to strip API keys, and added `requires_confirmation` toggle.
- [x] **1.2 Harden `CalculatorTool` (`tools/builtin.py`)** — Replaced `eval()` with a safe Python `ast` evaluator enforcing length, depth, exponent (`<= 100`), and magnitude (`1e100`) limits.
- [x] **1.3 Harden `FilesystemTool` (`tools/builtin.py`)** — Replaced `os.path.abspath` with `Path.resolve()` + `is_relative_to(root)`, added post-resolve secret denylist (`.env*`, `.git`, `*.pem`, `*.key`, `id_rsa*`, `credentials*`), 256 KB read cap, and `untrusted_output=True`.
- [x] **1.4 Fix `WebSearchTool` snippet extraction (`tools/builtin.py`)** — Extract both titles and HTML-unescaped snippets; tagged `untrusted_output=True`.
- [x] **1.5 Fix CLI bugs (`ui/cli.py`)** — Wired `--config <path>`, fixed voice `"quit"`/`"exit"`/`"goodbye"` exit handling, and added `/facts`, `/forget <key>`, and `/search <query>`.
- [x] **1.6 Fix `MockProvider` tool awareness (`assistant/llm.py`)** — Respect explicit tool lists before emitting tool calls.

---

## Phase 2 — HITL Safety Gates, Loop Guards & SQLite WAL + FTS5 Memory *(Completed)*

- [x] **2.1 Tool risk tiers & untrusted-output tagging (`tools/registry.py`, `assistant/orchestrator.py`)** — Added `requires_confirmation`, `untrusted_output`, interactive HITL callback, identical-call cycle detection, and `<untrusted_tool_output>` delimiters.
- [x] **2.2 Upgrade `Memory` to SQLite WAL + thread safety + FTS5 (`assistant/memory.py`)** — Enabled `WAL` mode, `busy_timeout=10000`, `RLock`, `conversations_fts` BM25 search with punctuation-safe sanitization, and session title updates.
- [x] **2.3 Config & CLI integration (`config/settings.py`, `config.yaml`, `ui/cli.py`)** — Added `tools.confirm_commands`, `tools.max_file_bytes`, and `--confirm-tools`.
- [x] **2.4 Security & feature regression test suite (`tests/test_security_and_upgrades.py`)** — Covered OWASP `LLM01`, `LLM02`, `LLM03`, `LLM06`, `ASI01`, `ASI02`, `ASI05`.

---

## Phase 3 — Streaming, Multi-Provider Expansion & Observability *(Completed)*

- [x] **3.1 Streaming responses + tool-call delta accumulation (`assistant/llm.py`, `assistant/orchestrator.py`, `ui/cli.py`)** — Added `StreamEvent`, `chat_stream()`, `Orchestrator.run_stream()`, OpenAI indexed tool-call delta accumulation, Anthropic `messages.stream()`, and CLI streaming (`--no-stream`).
- [x] **3.2 Token usage & cost accounting (`assistant/llm.py`, `assistant/memory.py`, `ui/cli.py`)** — Added 4-bucket `TokenUsage`, `MODEL_PRICING_PER_1M`, `usage_log` SQLite table, and `/usage`.
- [x] **3.3 Expand native providers (`assistant/llm.py`, `config/settings.py`, `.env.example`)** — Added `GeminiProvider` (`google-genai`) and `OllamaProvider` (`localhost:11434/v1`).
- [x] **3.4 Pluggable Web Search (`tools/builtin.py`, `config/settings.py`, `config.yaml`)** — Added `search_provider: auto | brave | tavily | ddg`.
- [x] **3.5 Rolling conversation compaction (`assistant/memory.py`, `assistant/orchestrator.py`, `ui/cli.py`)** — Added `summary` / `summarized_up_to_id` migration on `sessions`, auto-compaction at `summarize_threshold`, summary-aware `get_context()`, and `/compact`.

---

## Phase 4 — MCP v2 Host, Reminders/Scheduling & Modern CLI/Web UI *(Completed)*

- [x] **4.1 Packaging & code quality (`pyproject.toml`)** — Added PEP 621 `pyproject.toml` with optional extras (`[openai]`, `[anthropic]`, `[gemini]`, `[cli]`, `[web]`, `[mcp]`, `[reminders]`, `[semantic]`, `[voice]`, `[dev]`), console scripts (`assistant`, `assistant-web`), and `pytest`/`ruff`/`mypy` configs.
- [x] **4.2 CLI enhancements (`ui/cli.py`)** — Wired local reminders (`/reminders`, `create_reminder`, `list_reminders`, `cancel_reminder`), live streaming, `/usage`, `/compact`, `/search`, `/facts`, `/forget`, and `--confirm-tools`.
- [x] **4.3 MCP v2 Host integration (`plugins/mcp_host.py`)** — Implemented `McpHostManager`, `McpServerConfig`, and `McpToolAdapter` supporting Streamable HTTP and `stdio` MCP servers under `server__tool` namespaces with allowlists/denylists, untrusted-output tagging, HITL gates, and clean shutdown.
- [x] **4.4 Local reminders & proactive scheduling (`tools/reminders.py`)** — Added SQLite `ReminderStore`, `ReminderScheduler` (`APScheduler` v3 with daemon-thread fallback), macOS desktop notifications (`terminal-notifier` -> `osascript`), and reminder tools.
- [x] **4.5 Lightweight Local Web UI (`ui/web.py`)** — Added loopback-only (`127.0.0.1`) FastAPI + SSE Web UI (`/api/chat/stream`, `/api/search`, `/api/sessions`, `/api/usage`, Origin CSRF guard, and single-file dark HTML/JS frontend).

---

## Phase 5 — Hybrid Semantic Memory, Modern Local Voice & Evals *(Completed)*

- [x] **5.1 Hybrid FTS5 + `sqlite-vec` memory & fact reconciliation (`assistant/semantic.py`)** — Added `SemanticMemoryIndex` (`sqlite-vec` accelerated with pure-SQLite float32 cosine fallback), `FastEmbedBackend` (ONNX `BAAI/bge-small-en-v1.5`) + `HashEmbeddingBackend`, Reciprocal Rank Fusion (`rrf_fuse`, `k=60`), `memory_meta` model/dimension guard, and Mem0-style `reconcile_facts()` (`ADD`/`UPDATE`/`DELETE`/`NOOP`).
- [x] **5.2 Modern local voice pipeline (`ui/voice.py`, `requirements-voice.txt`)** — Upgraded to support `sounddevice`, `mlx-whisper` (Apple Silicon), `faster-whisper` (cross-platform), `kokoro-onnx`, `piper-tts`, `pyttsx3`, and macOS `say` with automatic discovery and graceful fallback.
- [x] **5.3 Behavioral evals (`evals/cases.yaml`, `evals/run_evals.py`)** — Added declarative behavioral & OWASP security evaluation harness (`python -m evals.run_evals`) passing 6/6 offline rubrics and runnable against live providers.
