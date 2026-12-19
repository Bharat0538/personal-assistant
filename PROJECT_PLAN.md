# Personal Assistant — Architecture, R&D & Roadmap

A local-first, extensible personal assistant written in Python: natural-language
chat (text or voice), persistent SQLite memory with full-text search, hardened
tool execution with human-in-the-loop (HITL) safety gates, and a plugin system
designed to grow into Model Context Protocol (MCP) integrations.

---

## 1. Vision & Design Principles

Personal assistants combine a conversational LLM with the ability to *act* —
search, read workspace files, run safe commands, and remember context across
sessions. This project builds that core in clean, minimal-dependency Python
guided by five principles:

1. **Local-first & private by default**: SQLite (`WAL` mode + `FTS5`) for
   conversations, sessions, and durable facts; an offline `mock` provider so
   the full loop works and tests pass with zero network or API keys.
2. **Defense-in-depth tool security**: Aligned with the **OWASP Top 10 for LLM
   Applications (2026)** and **OWASP Top 10 for Agentic Applications (2026)** —
   no `shell=True`, no `eval()`, symlink-safe filesystem sandboxing with secret
   denylists, untrusted-output delimiters, and HITL permission tiers.
3. **Lightweight native provider adapters**: Small internal `LLMProvider`
   abstraction over official SDKs (`openai`, `anthropic`, and planned
   `google-genai` / Ollama) instead of heavy meta-frameworks that lag behind
   SDK major releases.
4. **Unified tool & plugin surface**: Drop a `.py` file into `plugins/` for
   zero-IPC local tools, with a clean path to attach external **MCP v2**
   servers behind the same `ToolRegistry` facade.
5. **Incremental complexity**: Keep the core dependency footprint tiny; gate
   optional capabilities (semantic vector search, local neural voice, Web UI,
   scheduling) behind optional extras.

Non-goals for the core runtime: multi-tenant SaaS auth, hosted cloud backend,
or mobile native apps.

---

## 2. Architecture

```
                ┌──────────────────────────────────────┐
                │  Interfaces: ui/cli.py, ui/voice.py  │
                │  (Planned: Rich/PTK CLI, FastAPI UI) │
                └──────────────────┬───────────────────┘
                                   │
                                   ▼
                ┌──────────────────────────────────────┐
                │       assistant/orchestrator.py      │
                │  Context build -> LLM -> HITL Gate   │
                │  -> Tool loop (cycle & round guards) │
                └───────┬──────────────────────┬───────┘
                        │                      │
                        ▼                      ▼
         ┌────────────────────────┐   ┌───────────────────────────┐
         │    assistant/llm.py    │   │     tools/registry.py     │
         │  Mock | OpenAI |       │   │  Risk tiers & untrusted   │
         │  Anthropic             │   │  output tagging           │
         │  (Planned: Gemini,     │   └──────┬─────────────┬──────┘
         │   Ollama, Streaming)   │          │             │
         └────────────────────────┘          ▼             ▼
                                   ┌───────────────┐ ┌───────────────┐
                                   │tools/builtin  │ │plugins/loader │
                                   │calc (AST)     │ │plugins/*.py   │
                                   │fs (resolve)   │ │(Planned: MCP  │
                                   │cmd (no shell) │ │v2 Host bridge)│
                                   │web_search     │ └───────────────┘
                                   └───────────────┘
                        │
                        ▼
         ┌──────────────────────────────────────┐
         │         assistant/memory.py          │
         │  SQLite (WAL + busy_timeout + FTS5)  │
         │  conversations | sessions | facts    │
         │  (Planned: sqlite-vec + compaction)  │
         └──────────────────────────────────────┘
```

### Layer Responsibilities

| Layer | Files | Responsibility |
|---|---|---|
| Interface | `ui/cli.py`, `ui/voice.py` | Text/voice REPL, slash commands, HITL approval prompts, STT/TTS |
| Orchestrator | `assistant/orchestrator.py` | Multi-turn tool loop, untrusted-output delimiting, HITL gate, cycle/round guards |
| LLM Provider | `assistant/llm.py` | Common `LLMMessage`/`LLMResponse`/`LLMProvider` interface + provider factory |
| Memory | `assistant/memory.py` | SQLite (`WAL` + `FTS5`) for history, sessions, user facts, full-text search |
| Tools | `tools/registry.py`, `tools/builtin.py` | `Tool` base class (`requires_confirmation`, `untrusted_output`), `ToolRegistry`, hardened built-ins |
| Plugins | `plugins/loader.py`, `plugins/*.py` | Auto-discover `.py` modules exposing `register(registry)` |
| Config | `config/settings.py`, `config.yaml`, `.env` | Dataclass settings from YAML + `.env` / environment overrides |

### Conversation Turn Lifecycle

1. Persist the user message (`memory.add_message`) and touch session metadata.
2. Assemble context: system prompt (with untrusted-output handling guidance) +
   durable `user_facts` + recent session history (`max_conversation_history`).
3. Call the LLM provider with registered tool JSON schemas.
4. If tool calls are returned:
   - Detect repeated identical `(tool_name, args)` loops to prevent runaway cycles.
   - Check each tool's risk tier (`requires_confirmation`); prompt the user via
     the approval callback before executing side-effecting tools.
   - Execute the tool; capture any exception into `ToolResult(ok=False, error=...)`.
   - Wrap untrusted external outputs (web search, file contents) in explicit
     `<untrusted_tool_output>` delimiters before feeding back to the model.
   - Repeat up to `max_tool_rounds` (default `5`).
5. Save and return the final assistant response.

---

## 3. R&D Findings & Technology Decisions (Late 2026)

### 3.1 LLM Providers & Adapter Strategy

We keep lightweight native adapters (~100–150 LOC each) rather than pulling in
`litellm` (which historically lags major SDK releases and pins conflicting
`openai` major bounds) or locking the loop into a heavy agent framework.

| Provider | SDK | Recommended Default Models (Late 2026) | Notes |
|---|---|---|---|
| **Mock** | Built-in | `mock-model` | Offline deterministic demo & pytest suite; respects enabled tools |
| **OpenAI** | `openai` | Fast: `gpt-6-luna` / `gpt-4o-mini`<br>Balanced: `gpt-6.2-sol` / `gpt-6.1-terra` | Supports Chat Completions and Responses API; built-in retries/timeouts |
| **Anthropic** | `anthropic` | Fast: `claude-haiku-5-5`<br>Balanced: `claude-sonnet-5-5` | Requires alternating user/assistant turns and `tool_use`/`tool_result` blocks; prompt caching cuts repeat prefix cost up to 90–95% |
| **Google Gemini** *(Planned)* | `google-genai` | Fast: `gemini-3.5-flash-lite`<br>Balanced: `gemini-4-hydrogen` | Replaces EOL `google-generativeai`; pin explicit model IDs on `v1` |
| **Local (Ollama)** *(Planned)* | `openai` SDK w/ `base_url` or `ollama` | Local open-weights (e.g., `gemma4`, `qwen`, `llama`) | Target `http://localhost:11434/v1` Chat Completions for widest local tool-calling compatibility |

*Cost & observability guidance*: When implementing token accounting, track four
buckets (`uncached_input`, `cache_write`, `cache_read`, `output`) and place
static system prompts + tool definitions first in the prompt prefix to maximize
provider prompt-cache hits.

### 3.2 Memory Architecture (SQLite-First)

- **Baseline (Implemented)**: Single SQLite database (`data/assistant.db`) with
  `PRAGMA journal_mode=WAL` and `PRAGMA busy_timeout=10000`, thread-safe write
  serialization via `threading.RLock`, and **SQLite FTS5** (`conversations_fts`
  with triggers) for fast BM25 full-text search across past conversations via
  `memory.search_history(query)` and `/search <query>`.
- **Next-Stage Hybrid Search (Planned)**: Add **`sqlite-vec`** (`vec0` virtual
  table inside the same `.db` file, ~165 kB wheel) paired with **`fastembed`**
  (`BAAI/bge-small-en-v1.5`, ONNX Runtime, ~215 MB RAM, ~0.4 s cold start —
  avoiding PyTorch's ~1.8 GB footprint) and **Reciprocal Rank Fusion (RRF,
  `k=60`)** combining FTS5 + vector rankings. Store embedding model name and
  dimension in a `meta` table to detect re-embed migrations safely.
- **Compaction & Fact Extraction (Planned)**: Adopt a Letta/Mem0-inspired
  tiered context model: rolling structured session summaries (*Decisions*,
  *Open Tasks*, *Constraints*, *Key Entities*) triggered by a token budget with
  15–20% headroom, plus async `ADD`/`UPDATE`/`DELETE`/`NOOP` reconciliation
  into `user_facts`.

### 3.3 Tools, Plugins & MCP v2 Coexistence

- Keep `plugins/*.py` for fast, zero-IPC local Python tools.
- For external SaaS/OS ecosystems (Calendar, Email, GitHub, Jira), plan an
  `McpHostManager` using the official **`mcp` v2** Python SDK that adapts
  remote/stdio MCP tools into `ToolRegistry` (namespaced `server__tool`).
- **Practitioner mitigations for MCP**:
  - Avoid context bloat (50+ eager MCP tools can burn 50K+ tokens) via server
    allowlists and on-demand tool schema loading.
  - Prefer Streamable HTTP for long-lived servers; for `stdio` servers, spawn
    in dedicated process groups (`setsid`) and reap child trees on exit to
    prevent orphaned grandchildren.
  - Never treat MCP as a security boundary — enforce HITL confirmation and
    allowlists inside `ToolRegistry`.

### 3.4 Web Search

- DuckDuckGo HTML scraping is zero-key and convenient for an MVP, but fragile
  under rate limits (`HTTP 202`).
- Immediate fix: extract both titles **and** snippets cleanly from DuckDuckGo
  HTML with HTML-entity unescaping.
- Planned upgrade: pluggable search backends supporting **Brave Search API**
  (free $5/mo credit = 1,000 req/mo, 50 RPS) or **Tavily** (1,000 free
  credits/mo, clean LLM-ready snippets/extract), with `ddgs` (`backend="auto"`)
  as a zero-key fallback.

### 3.5 Voice Pipeline (Apple Silicon + Cross-Platform)

- Current optional voice hooks support macOS `say` / `pyttsx3` (TTS) and
  `SpeechRecognition` (STT).
- Known macOS pitfall: `pyaudio` frequently fails to compile or hits arm64/x86
  PortAudio mismatches on Apple Silicon.
- Planned modern local voice extra:
  - **Audio I/O**: `sounddevice` (bundles PortAudio wheels on macOS/Windows).
  - **VAD**: `silero-vad[onnx-cpu]` (~2 MB ONNX model, <1 ms/chunk, no PyTorch).
  - **STT**: `faster-whisper` (cross-platform, bundles FFmpeg via PyAV, built-in
    Silero VAD) and optional `mlx-whisper` on Apple Silicon Macs.
  - **TTS**: `kokoro-onnx` (high quality, ~80–300 MB, Apache-2.0 weights;
    note Python `<3.14` requirement) or `piper-tts` (embeds `espeak-ng`, fast,
    GPL-3.0), retaining macOS `say` as the zero-dependency default.

### 3.6 Scheduling, CLI & Local Web UI

- **Local Reminders & Scheduling**: `APScheduler` v3 (`3.11.x` stable; avoid
  alpha v4) with a SQLite jobstore for in-process scheduling, paired with
  `terminal-notifier` (or `osascript` fallback) for macOS notifications and
  optional `launchd` `LaunchAgent` (idempotent catch-up logic for wake/sleep).
- **CLI UX**: Upgrade `input()`/`print()` to **`rich`** (Markdown, tables,
  streaming live output) + **`prompt_toolkit`** (history, autocomplete,
  multiline, wrapped with `patch_stdout`).
- **Web UI**: Lightweight **`FastAPI`** server bound strictly to `127.0.0.1`
  using FastAPI's built-in SSE (`fastapi.sse.EventSourceResponse`) + minimal
  single-file HTML/HTMX frontend with CSRF/Origin checks.

---

## 4. Security & Threat Model (OWASP 2026 Baseline)

Mapped to **OWASP Top 10 for LLM Applications (2026)** (`LLM01`–`LLM10`) and
**OWASP Top 10 for Agentic Applications (2026)** (`ASI01`–`ASI10`):

| Threat | OWASP Ref | Vulnerability in Initial MVP | Hardening Control |
|---|---|---|---|
| **Command / Shell Injection** | `ASI02`, `ASI05` | `subprocess.run(cmd, shell=True)` checked only `cmd.split()[0]`, allowing `ls; rm -rf /` or `echo $(cat .env)` | Parse with `shlex.split()`, reject shell metacharacters, run with `shell=False`, scrub `env` to a minimal allow-listed dict (stripping all API keys) |
| **Arbitrary Code / CPU DoS in Math** | `LLM06`, `ASI05` | `eval(expr, {"__builtins__": {}}, {})` allowed `9**9**9` CPU/memory DoS | Safe `ast.parse(..., mode="eval")` evaluator with strict node/operator allowlist, max expression length, max AST depth, and exponent/magnitude caps |
| **Symlink Escape & Secret Exfiltration** | `LLM02`, `ASI02` | `os.path.abspath` did not resolve symlinks; `.env` and `.git` inside project root were readable by the LLM | `Path.resolve()` + `is_relative_to(root)`, post-resolve secret denylist (`.env*`, `.git`, `*.pem`, `*.key`, `id_rsa*`, `credentials*`), and max file read size cap (default 256 KB) |
| **Excessive Agency** | `LLM03`, `ASI03` | All tools executed unconditionally | Tool risk tiers: Tier 0 read-only auto-approve (`calculator`, `filesystem`, `web_search`) vs Tier 1 `requires_confirmation=True` (e.g., `run_command` or future write/email tools) gated by an interactive HITL callback |
| **Indirect Prompt Injection** | `LLM01`, `ASI01` | Raw web search and file contents injected directly as tool JSON | Tag untrusted tools (`untrusted_output=True`), wrap outputs in explicit `<untrusted_tool_output>` delimiters, and instruct the model to treat enclosed content strictly as data |
| **Runaway Tool Loops** | `LLM06`, `ASI08` | Repeated identical tool calls burned all rounds | Identical-call cycle detection + `max_tool_rounds` ceiling |

---

## 5. Data Model (`data/assistant.db`)

- `conversations(id, session_id, role, content, created_at)` — indexed on `(session_id, id)`
- `conversations_fts` — SQLite FTS5 virtual table (`content='conversations'`) synced via `AFTER INSERT / DELETE / UPDATE` triggers for BM25 keyword search
- `sessions(session_id, title, created_at, updated_at)`
- `user_facts(key, value, updated_at)` — durable user key-value facts

SQLite connection settings: `PRAGMA journal_mode=WAL;`, `PRAGMA busy_timeout=10000;`, `PRAGMA foreign_keys=ON;`, serialized with an internal `threading.RLock`.

---

## 6. Roadmap & Implementation Plan

See **[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)** for the full 5-phase
engineering breakdown, file-level tasks, acceptance criteria, and completion
status.
