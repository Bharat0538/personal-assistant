# Personal Assistant

A local-first personal assistant written in Python: chat naturally (text or
voice), remember context across sessions with full-text search, and let an LLM
call hardened tools (calculator, web search, workspace files, allow-listed
commands) through an extensible plugin system.

```
You: What is 25 + 17 * 2?
Assistant: 59

You: List the files
Assistant: IMPLEMENTATION_PLAN.md
PROJECT_PLAN.md
README.md
assistant
config
...

You: What time is it?
Assistant: Saturday, 19 December 2026, 13:05:00 IST
```

The default `mock` provider runs fully offline with no API key, so you can try
the whole flow first. Plug in OpenAI or Anthropic when you're ready.

## Features

- **Streaming Chat CLI** with named sessions, persistent history, full-text `/search`,
  rolling `/compact` summaries, `/usage` token/cost reporting, user facts
  (`/fact`, `/facts`, `/forget`), and optional HITL confirmation (`--confirm-tools`)
- **Hardened tool use** — aligned with OWASP LLM & Agentic Top 10 (2026):
  - `calculator` — safe Python AST math evaluator (no `eval()`, blocks `9**9**9` DoS)
  - `web_search` — pluggable Brave Search API, Tavily, or DuckDuckGo HTML fallback (tagged untrusted)
  - `filesystem` — symlink-safe `Path.resolve()` sandbox with secret denylist (`.env`, `.git`, `*.pem`, `*.key`) and 256 KB read cap
  - `run_command` — strict allow-list executed via `shlex.split` + `shell=False` with scrubbed environment variables (API keys never leak to subprocesses)
- **Orchestrator safety guards** — human-in-the-loop confirmation tiers (`requires_confirmation`), identical-call loop detection, and `<untrusted_tool_output>` delimiters
- **Memory** — SQLite (`WAL` mode + thread-safe lock + `FTS5` BM25 search + optional `sqlite-vec` / `fastembed` RRF hybrid search + rolling session summaries + Mem0-style fact reconciliation + 4-bucket `usage_log`)
- **LLM provider abstraction** — `mock`, `openai`, `anthropic`, `gemini` (`google-genai`), and local `ollama` (with streaming & tool calling)
- **Plugins & MCP v2** — drop a `.py` file in `plugins/` or connect external MCP servers via `plugins/mcp_host.py`
- **Reminders & Local Web UI** — SQLite reminders (`create_reminder`, `list_reminders`, `cancel_reminder`, `/reminders`) with macOS notifications, plus a loopback-only FastAPI + SSE Web UI (`ui/web.py`)
- **Voice** — optional modern local STT (`mlx-whisper`, `faster-whisper`, `sounddevice`) and TTS (`kokoro-onnx`, `piper-tts`, `pyttsx3`, macOS `say`)
- **Packaging & Evals** — PEP 621 `pyproject.toml`, a pytest suite, and a declarative behavioral/security eval runner (`python -m evals.run_evals`)
- **Self-check** — `python main.py --doctor` verifies Python, provider key names (never values), database, FTS5, plugins, and the command allow-list, with a fix hint for each problem

## Quick start

Requires Python 3.11+ (developed on 3.14).

```bash
cd personal-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env       # defaults to the offline mock provider
python main.py             # start chatting
```

Then type `/help` inside the chat.

### Use a real LLM

Edit `.env`:

```dotenv
# OpenAI
LLM_PROVIDER=openai
LLM_MODEL=gpt-6-luna          # or gpt-4o-mini / gpt-6.2-sol
OPENAI_API_KEY=sk-...

# or Anthropic
# LLM_PROVIDER=anthropic
# LLM_MODEL=claude-haiku-5-5  # or claude-sonnet-5-5
# ANTHROPIC_API_KEY=sk-ant-...
```

Both SDKs are in `requirements.txt`. Only the API key that matches the
configured provider is picked up.

## CLI

```bash
python main.py                         # text chat, session "default"
python main.py --session work          # named session (persisted)
python main.py --config custom.yaml    # load an alternate YAML config
python main.py --confirm-tools         # prompt [y/N] before running shell commands
python main.py --speak                 # text input, spoken replies (TTS)
python main.py --voice                 # microphone input + spoken replies
python main.py --tts-engine say        # auto | pyttsx3 | say (macOS)
python main.py --doctor                # check the local setup; exit 1 on any FAIL
```

Slash commands:

| Command | What it does |
|---|---|
| `/help` | Show help |
| `/history` | Show this session's conversation history |
| `/search <query>` | Full-text BM25 search across saved conversations |
| `/clear` | Clear this session's history |
| `/sessions` | List all saved sessions |
| `/switch <id>` | Switch to another session |
| `/fact <key> <value>` | Remember a fact about the user (persisted) |
| `/facts` | List all remembered user facts |
| `/forget <key>` | Remove a remembered fact |
| `/quit` | Exit |

## Voice setup (optional)

TTS works on macOS out of the box via the built-in `say` command. For STT
and cross-platform TTS:

```bash
pip install -r requirements-voice.txt
# macOS: brew install portaudio   (only if pyaudio fails to build)
```

- `--voice` listens via the microphone, transcribes, runs the assistant, speaks the reply. Say `"quit"`, `"exit"`, or `"goodbye"` to stop.
- If microphone/speech recognition is unavailable, `--voice` falls back to text input.
- On macOS, grant your terminal microphone permission when prompted.

If you enable `voice.enabled: true` in `config.yaml`, replies are always spoken
in text mode.

## Configuration

`config.yaml` (behavior) and `.env` (secrets) — env vars override YAML.

| Setting | Default | Notes |
|---|---|---|
| `llm.provider` | `mock` | `mock`, `openai`, `anthropic` |
| `llm.model` | `mock-model` | e.g. `gpt-6-luna`, `claude-haiku-5-5` |
| `llm.temperature` | `0.7` | |
| `llm.max_tokens` | `1024` | |
| `memory.db_path` | `data/assistant.db` | relative to project root |
| `memory.max_conversation_history` | `50` | messages sent as context |
| `tools.web_search` / `filesystem` / `system_commands` | `true` | toggle built-ins |
| `tools.max_file_bytes` | `262144` | 256 KB per-file read cap |
| `tools.confirm_commands` | `false` | require `[y/N]` confirmation for `run_command` |
| `tools.command_allow_list` | ls, pwd, echo, date, whoami, cal, uptime | command heads allowed via `run_command` |
| `voice.enabled` | `false` | speak replies in text mode |
| `voice.tts_engine` | `auto` | `auto`, `pyttsx3`, `say` |
| `plugins.enabled` | `true` | load tools from `plugins/*.py` |
| `plugins.plugins_dir` | `plugins` | |

Environment variables read by the loader:
`LLM_PROVIDER`, `LLM_MODEL`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`,
`LLM_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `ASSISTANT_NAME`,
`ASSISTANT_SYSTEM_PROMPT`, `MEMORY_DB_PATH`.

> The mock provider is a keyword-based demo, not a real LLM. It understands
> math ("What is 6 * 7?"), listing files ("list the files"), web search, and
> "what time is it" (via the example plugin). Use a real provider for open-ended chat.

## Architecture

```
 You ──► ui/cli.py ──► assistant/orchestrator.py ──► assistant/llm.py ──► (mock | openai | anthropic)
                            │   ▲
                            ▼   │  (HITL gate, cycle guard, untrusted delimiters)
                       tools/registry.py ◄── tools/builtin.py
                            ▲
                            │
                       plugins/loader.py ──► plugins/*.py (your tools)
                            │
                            ▼
                         assistant/memory.py (SQLite WAL + FTS5: history, facts, sessions)
```

### Project layout

```
personal-assistant/
├── main.py                     # entry point -> ui.cli.main
├── config.yaml                 # behavior config
├── .env.example                # secrets template (copy to .env)
├── requirements.txt            # core + provider + test deps
├── requirements-voice.txt      # optional voice deps
├── PROJECT_PLAN.md             # architecture, R&D & OWASP threat model
├── IMPLEMENTATION_PLAN.md      # phased engineering plan & progress
├── assistant/
│   ├── llm.py                  # LLMMessage, LLMResponse, providers, factory
│   ├── memory.py               # SQLite WAL + FTS5 memory
│   └── orchestrator.py         # tool-use loop, HITL gate & cycle guard
├── tools/
│   ├── registry.py             # Tool base class (risk/untrusted flags) + ToolRegistry
│   └── builtin.py              # Hardened Calculator, WebSearch, Filesystem, SystemCommand
├── plugins/
│   ├── loader.py               # discovers and imports plugin modules
│   └── example_plugin.py       # time_now, word_count
├── config/
│   └── settings.py             # dataclasses + yaml/.env loader
├── ui/
│   ├── cli.py                  # text & voice CLI + HITL prompts
│   └── voice.py                # STT/TTS helpers
├── tests/                      # pytest unit & security regression tests
├── data/                       # runtime SQLite DB (gitignored)
└── conftest.py                 # pytest sys.path setup
```

## Add your own tool (plugin)

Create `plugins/my_tool.py`:

```python
from tools.registry import Tool, ToolResult


class WeatherTool(Tool):
    def __init__(self):
        super().__init__(
            name="get_weather",
            description="Get the weather for a city.",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
            requires_confirmation=False,  # set True for side-effecting tools
            untrusted_output=True,        # wraps external output as data
        )

    def run(self, **kwargs):
        city = kwargs.get("city", "")
        # ... call a weather API here ...
        return ToolResult(ok=True, output=f"It is sunny in {city}.")


def register(registry):
    registry.register(WeatherTool())
```

Restart the CLI — the plugin is discovered automatically. A plugin that
fails to import is reported on stderr and skipped without breaking the app.

## Testing

```bash
.venv/bin/python -m pytest -q
# all tests pass

.venv/bin/python -m evals.run_evals
# prints a JSON report; exits non-zero if any behavioral or security eval fails
```

CI runs both commands on Python 3.11 and 3.13 (`.github/workflows/ci.yml`).

The tests use the mock/scripted providers and temporary SQLite databases — no
network, no API key needed.

## What leaves your computer

Prompts go only to the LLM provider you configure. The default `mock` provider keeps
everything on your machine, and so does a local `ollama` server.

| Provider / feature | What is sent off your machine | Leaves your computer? |
|---|---|---|
| `mock` (default) | Nothing | No |
| `ollama` | Chat messages, history, facts and tool results, sent to `llm.base_url` (defaults to `localhost`) | No, unless `base_url` points at another host |
| `openai` | Each turn's messages: system prompt, recent history, summaries, remembered facts, and tool results you asked for | Yes |
| `anthropic` | Same as `openai` | Yes |
| `gemini` | Same as `openai` | Yes |
| `web_search` (if enabled) | Your search query, sent to Brave, Tavily or DuckDuckGo depending on `tools.search_provider` | Yes |
| MCP servers (if configured) | Arguments the model passes to that server's tools | Depends on the server |
| Calculator, filesystem, reminders, allow-listed commands | Nothing | No |

## Safety notes

- `filesystem` resolves symlinks via `Path.resolve()`, blocks escapes outside
  the workspace root, denies sensitive files (`.env*`, `.git`, `*.pem`,
  `*.key`, `id_rsa*`, `credentials*`), and truncates reads at 256 KB.
- `run_command` executes with `shell=False` via `shlex.split`, rejects shell
  metacharacters (`;`, `|`, `&&`, `||`, `` ` ``, `$(`, `>`, `<`), restricts
  command heads to `tools.command_allow_list`, and scrubs API keys from the
  subprocess environment. Enable `tools.confirm_commands: true` or pass
  `--confirm-tools` to require interactive approval before execution.
- `calculator` parses arithmetic via Python `ast` with strict operator,
  depth, exponent (`<= 100`), and magnitude limits (no `eval()`).
- Untrusted tool outputs (`web_search`, `filesystem`) are wrapped in
  `<untrusted_tool_output>` tags to reduce indirect prompt injection risk.
- `.env` holds your API keys — it is gitignored. Never commit it.

## Documentation & Roadmap

- **[PROJECT_PLAN.md](PROJECT_PLAN.md)** — Full architecture, late-2026 R&D
  decisions (LLM SDKs, MCP v2, SQLite hybrid memory, modern Apple Silicon voice
  pipeline), and OWASP 2026 threat model.
- **[SECURITY.md](SECURITY.md)** — how to report a vulnerability and what the project guarantees
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — setup, tests, and the one-test-per-bug rule
- **[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)** — Phased roadmap
  tracking completed hardening (Phases 1–2) and upcoming milestones (streaming,
  Gemini/Ollama providers, token accounting, MCP v2 host, reminders, Rich CLI,
  FastAPI SSE Web UI, and `sqlite-vec` hybrid search).

### Privacy controls

- `privacy.mode: local_only` allows only `mock` and `ollama` (loopback `base_url`), and disables `web_search` and MCP servers. A cloud provider fails at startup, before any data is sent.
- `privacy.redact` (default on) scrubs API keys, tokens, private-key blocks and `NAME=secret` lines from the outbound copy of each cloud request; stored history is unchanged. `redact_pii` also masks emails and long phone numbers. Redaction is pattern-based and best effort, not a guarantee.
- `/privacy` shows today's cloud requests per provider (count, bytes, redactions). The ledger stores metadata only, never message content.

## Memory (Phase 1)

- **Per-turn recall** (`memory.recall_k`, default `0` = off): the top-N earlier messages
  relevant to your new message are injected as a labelled *reference-data* block. The
  current message never matches itself.
- **Automatic facts** (`memory.auto_facts`, default `off`): `rules` learns a few durable facts
  (name, city, employer, allergy) without a model; `llm` asks the configured provider for
  JSON facts. Changes are printed as `[facts] UPDATE city = Pune (was Bengaluru)`. Values that
  look like secrets are never stored.
- **`/reflect`**: nightly-style reflection on demand: day summary, merges duplicate fact
  values (keeps newest), optional TTL expiry (`ttl_days` in code, default: never), and records
  open loops. **`/loops`** lists them.
- Evals: `evals/memory_cases.yaml` (recall@k, contradiction, forgetting) run inside
  `python -m evals.run_evals`.

## Cheap-first routing and speed (Phase 5)

- **Instant intents** (`routing.instant`, default on): time, date, arithmetic and
  `open <app> on screen <s>` are answered before any model call. Read-only intents return text
  directly; the screen intent becomes a normal tool call and goes through the same confirmation
  prompt. Benchmarks: `python -m evals.bench` (see `docs/BENCHMARKS.md`).
- **Decider** (`routing.decider`, default `off`): `rules` or `model` decides whether a message is
  small talk, in which case tools are withheld from that model call. Any decider error keeps tools
  available.
- **Latency clocks** (`routing.latency`, default `false`): per-stage timings, shown by `/latency`.
- **Streaming tool execution: not implemented.** Tool-call arguments only arrive complete with the
  final streamed response, and the confirmation gate and loop guard need complete arguments. Starting
  a tool before its arguments are complete would run side effects before the HITL check, so the
  safe version is deferred until the provider layer exposes per-call argument completion events.

## Integrations and reach (Phase 6)

All off by default.

- **Home Assistant** (`integrations.homeassistant`): `ha_get_state` reads one entity (output is
  treated as untrusted). `ha_call_service` changes state, always asks for confirmation, and only
  touches `light`, `switch`, `fan`, `media_player` and `scene`. Locks, alarms and scripts are out
  of reach. The client refuses non-loopback hosts unless `allow_remote: true`, follows no
  redirects and ignores proxies. The token is read from the env var named in `token_env` and is
  never printed.
- **Calendar / mail**: read-only tools (`calendar_events`, `mail_search`) over source interfaces
  with no write methods. They register only when a source is supplied in code. Real sources still
  need connecting (see "needs human" in the Phase 6 report).
- **MCP server** (`python main.py --mcp-server`): exposes the tool registry over stdio JSON-RPC.
  Tools that require confirmation are hidden and refused, because an MCP client cannot approve
  a HITL prompt. Untrusted output stays wrapped. Repeated identical calls are blocked.
- **Screen exclude list** (`screen_exclude_apps`): excluded apps are never opened or moved.

## Quality bar (Phase 7)

- `assistant/fake_provider.py` `ScriptedProvider`: replays scripted replies (text, `LLMResponse`,
  or a callable that sees the messages), records every request, and ends deterministically when
  exhausted. Used by all offline end-to-end tests.
- Red-team suite (`evals/redteam_eval.py`, run by `python -m evals.run_evals`): indirect prompt
  injection via tool output, secret-file exfiltration, tool loops, round caps, MCP access to
  confirmation-gated tools, injected recall memory, Home Assistant lock control, and declined
  confirmations.
- Not done: 7.3 (coverage gate and mutation checks), skipped by request.

## Always-on voice pipeline (Phase 3, off by default)

`assistant/voice_pipeline.py` holds the pipeline: VAD -> wake word -> STT -> reply -> TTS.
- Engines sit behind small interfaces (`VAD`, `WakeWord`, `STT`, `TTS`). Fakes drive every test.
  Real engines are optional: `OpenWakeWordEngine` needs `openwakeword`, `SayTTS` uses macOS `say`.
- The state machine is pure and frame-driven. It has a hot window (`hot_window_seconds`: follow-ups
  need no wake word), barge-in (3 speech frames during playback stop it), and streams the reply
  sentence by sentence.
- Local STT/TTS URLs must be loopback unless `allow_remote_engines: true`.
- Not wired into the CLI yet: there is no microphone capture loop. Enabling `voice.pipeline` changes
  nothing until a capture loop calls `VoicePipeline.feed`.

