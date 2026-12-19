# Improvement Plan — Personal Assistant ("Jarvis-lite", local-first)

_Written 2026-12-19. Inputs: a full read of this repo, a read of the local reference project
`../freefall` (open-source voice + screen agent, MIT), and web research (sources at the end)._

## 1. Where we are

A solid, security-minded **text-first** agent core: orchestrator loop with HITL gates and loop
guards, 5 LLM providers behind one interface, SQLite memory (FTS5 + optional vectors), plugins,
MCP host, reminders, CLI/Web/voice UIs, 108 tests, 6 evals.

What it is **not yet**: proactive, ambient, or measurably fast. Specifically:

| Gap | Evidence in code |
|---|---|
| Memory is stored but barely *used* | `get_context()` injects facts + summary only; `hybrid_search` / `reconcile_facts` exist in `assistant/semantic.py` but nothing calls them per turn, and nothing extracts facts from conversation automatically |
| "Proactive" = timed reminders only | `tools/reminders.py` scheduler fires notifications; no triggers, no planning loop, no digest |
| Voice is push-style | `ui/voice.py` records a fixed window then transcribes; no wake word, VAD, barge-in or streaming TTS |
| Every request pays a full LLM round trip | no no-model fast path for "what time is it", "open Safari", "scroll down" |
| Cloud providers receive raw context | no redaction layer, no egress allowlist, no per-turn "what left my machine" record |
| No self-diagnosis | no `doctor` command; failures surface as stack traces or silent fallbacks |
| No latency visibility | token cost is logged; wall-clock per stage is not |
| Project hygiene | no CI, no SECURITY.md/CONTRIBUTING, hardcoded MCP path in `config.yaml`, README test count drifts |
| Screen plugin | only mock-tested; needs a real two-display check |

## 2. What the reference projects teach

### 2.1 Freefall (local, `../freefall`) — a voice + screen agent
Different category (it drives the mouse/keyboard), but its **engineering discipline** is the best
reference we have. Things worth borrowing:

1. **Typed "decision model" separate from the planner.** Small bounded questions (is this for me?
   is the step done? is this risky?) go to a fast/cheap backend (`src/freefall/decide/`: local
   heuristic, structured output, dedicated API). The big model only plans. → We should route
   *intent classification and risk checks* to a small model or heuristic.
2. **Instant commands with no model** (`instant.py`, ~1 ms): "scroll down", "open Safari",
   "again". → Our `/time`, calc, reminders, screen moves, "open X on screen B" can be matched
   locally before any LLM call.
3. **Streaming execution:** each command line runs the moment the planner finishes writing it,
   and risk is assessed per line in parallel. → Start executing the first tool call while the
   rest of the reply streams; assess confirmation need as arguments arrive.
4. **Six clocks** (observe, transport, inference, dispatch, app response, feedback) logged to
   JSONL, with `replay` and offline benchmarks (`BENCHMARKS.md`, `make bench-speed`). → Latency
   becomes a tracked, regression-tested number instead of a feeling.
5. **Safety as layered, testable rules:** gate + risk + confirmation, kill switch (Esc twice),
   "your input wins", password fields never read, per-app Private mode, `--exclude-app`.
   Hundreds of tiny, named regression tests (`test_gate_*`, `test_egress_allowlist.py`,
   `test_redact.py`). → Copy the *style*: one small test per incident.
6. **Honest disclosure.** "What leaves your computer" table in the README, first-run consent,
   menu-bar indicator of what goes where, local-only STT host enforcement (127.0.0.1, no
   redirects/proxies). → We should publish the same table and enforce it in code.
7. **`doctor` command** that lists missing permissions/keys (names, never values) and how to
   fix them; `doctor --ping` for provider reachability.
8. **Deterministic fakes** (`fake:` providers, `fake` live agent) so the whole pipeline is
   testable offline. Our `MockProvider` is a keyword demo; it should become a scriptable fake.
9. **`tested_models.json`** — an explicit record of which models were verified for which job.
10. **MCP server exposure** (`freefall mcp`): other agents drive it through the same safety gate.
11. **Release hygiene:** SECURITY.md, CONTRIBUTING.md, CI, pinned deps, signed-update keys.

### 2.2 Open-source "Jarvis"-style assistants (web research)
- **isair/jarvis** — offline, wake word anywhere in the sentence, a *hot window* after speech
  where follow-ups need no wake word, knowledge-graph memory.
- **OpenJarvis (Stanford, Apache-2.0)** — framework for local-first agents that call cloud only
  when needed; ships scheduled-monitor and morning-digest presets (the proactive pattern).
- **IDUS** — wake word + VAD + STT + TTS + speaker ID, plus a **nightly reflection** step in its
  brain layer.
- **PanPenek/JarvisAi** — openWakeWord + local STT/TTS + SQLite + ChromaDB, ~31 tools.
- **Home Assistant Assist / Wyoming** — the proven modular voice stack: openWakeWord → Whisper
  (or Speech-to-Phrase) → intent → LLM → Piper, each a separate service over the Wyoming
  protocol, runnable on other machines or Raspberry Pi satellites.
- **Mem0 vs Letta** — Mem0 is a drop-in memory layer (add/update/delete/retrieve); Letta is a
  full agent framework with self-editing memory tiers. Benchmarks are vendor-reported and
  conflict; treat as directional. Our `reconcile_facts` already mirrors Mem0's ADD/UPDATE/DELETE.

_Caveat:_ several of these are early-stage projects described by their own READMEs. Verify
license, activity and the real proactive behaviour before depending on any of them. Borrow
ideas, not code, unless a license check says otherwise.

## 3. Target architecture

```
 sensors / triggers                      brain                               actuators
┌──────────────────┐   events   ┌──────────────────────────┐   tool calls  ┌───────────────┐
│ mic (wake word)  │──────────▶│ Intent router             │─────────────▶│ tools/plugins │
│ clock / cron     │           │  1. instant rules (no LLM)│              │ screens, shell│
│ calendar (MCP)   │           │  2. small decider model   │              │ files, MCP    │
│ file watch       │           │  3. full orchestrator     │              └───────────────┘
│ screen/app focus │           └────────────┬─────────────┘                      ▲
└──────────────────┘                        │                                    │
                                   ┌────────▼─────────┐   policy: notify | ask | act
                                   │ Memory service   │◀──────── Proactive engine ┘
                                   │ facts · summaries│   (event bus, rules, digest,
                                   │ hybrid retrieval │    quiet hours, budgets)
                                   │ nightly reflect  │
                                   └──────────────────┘
        cross-cutting: egress allowlist + redaction · privacy ledger · latency clocks · doctor
```

Principles: (1) cheap-first routing — rules, then small model, then big model; (2) every outbound
byte is explainable; (3) proactive actions default to *notify*, escalate to *ask*, and only *act*
on explicitly allow-listed low-risk tools; (4) every behaviour has an offline deterministic test.

## 4. Roadmap

Effort: S ≤ ½ day, M ≈ 1–2 days, L ≈ 3+ days. **Model** = who should do it (see §5).

### Phase 0 — Hygiene and truth (S)
- [ ] 0.1 `assistant doctor` / `python main.py --doctor`: python version, provider + key presence
  (names only), DB writable, FTS5 + sqlite-vec available, plugin load report, MCP connect check,
  macOS permissions hints for screen plugin. `--ping` optional. **Haiku**
- [ ] 0.2 GitHub Actions CI (pytest + evals on 3.11/3.13), SECURITY.md, CONTRIBUTING.md. **Haiku**
- [ ] 0.3 Make `config.yaml` portable: MCP server paths via `${VAR}`/relative, ship
  `config.example.yaml`; stop committing user paths. **Haiku**
- [ ] 0.4 README: generated test count, "What leaves your computer" table. **Haiku**
- [ ] 0.5 Real two-display test of `screen_control` and record results. **Human**

### Phase 1 — Memory that actually helps (M) — design **Sonnet/Opus**, code Haiku
- [x] 1.1 Per-turn retrieval: before the LLM call, run `hybrid_search` on the user message and
  inject top-k snippets (bounded tokens, labelled as memory, excluded from untrusted wrapper).
- [x] 1.2 Automatic fact extraction after each turn using a small model, emitting
  ADD/UPDATE/DELETE/NOOP into `reconcile_facts`; show facts changed in the CLI (`/facts` diff);
  never store secrets (reuse redaction from Phase 4).
- [x] 1.3 Nightly reflection job: summarize day, merge duplicate facts, expire stale ones,
  write "open loops" list for the proactive engine.
- [x] 1.4 Evals: recall@k fixtures, contradiction handling ("I moved to Pune"), forgetting.

### Phase 2 — Proactive engine (L) — design **Opus/Sonnet**
- [ ] 2.1 Event bus (`assistant/events.py`): typed events (`TimeTick`, `ReminderDue`,
  `CalendarChanged`, `FileChanged`, `AppFocused`, `UserSpoke`).
- [ ] 2.2 Trigger rules in YAML (`when` event → `then` skill/tool, `mode: notify|ask|act`,
  `quiet_hours`, `max_per_day`, `cooldown`). Default mode is `notify`.
- [ ] 2.3 Morning/evening digest agent (calendar + reminders + open loops + weather via MCP).
- [ ] 2.4 Anti-nag budget: rate-limit, dedupe, and learn dismissals ("don't tell me about X").
- [ ] 2.5 Tests with a fake clock (steal Freefall's `coarse_clock` idea).

### Phase 3 — Always-on voice (L) — design **Sonnet**, glue Haiku
- [~] interfaces + fakes done; real engines untested (needs human) 3.1 Pipeline modules with swappable engines: VAD → wake word (openWakeWord) → STT
  (whisper.cpp/mlx-whisper) → router → TTS (Piper/Kokoro/`say`). Define a tiny
  interface so a Wyoming satellite can replace any stage later.
- [x] 3.2 Hot window after replies (isair-style): follow-ups need no wake word for N seconds.
- [x] barge-in logic; real playback needs human 3.3 Barge-in: speech during TTS stops playback; stream TTS sentence by sentence.
- [x] 3.4 Local-only enforcement: STT/TTS hosts restricted to loopback unless explicitly allowed.
- [x] turn_to_first_audio (utterance start -> first sentence) 3.5 Latency clocks on every stage (wake → first audio).

### Phase 4 — Privacy you can prove (M) — design **Sonnet**
- [ ] 4.1 Egress allowlist: all HTTP from providers/tools passes one client that checks host
  against config; violations raise and log.
- [ ] 4.2 Redaction pass before cloud calls (keys, tokens, emails/phones optional, `.env`-style
  lines); unit tests per pattern (copy Freefall's one-test-per-incident habit).
- [ ] 4.3 Privacy ledger table `egress_log(ts, provider, bytes, redactions, session)` and
  `/privacy` command: "what left my machine today".
- [ ] 4.4 "Local profile": one switch that selects Ollama + local STT/TTS and blocks cloud hosts.
- [ ] 4.5 `tested_models.json`: which local/cloud models passed the tool-use evals.

### Phase 5 — Cheap-first routing & speed (M)
- [x] 5.1 Instant-intent rules (time, date, math, reminders "in 10 minutes", "open X on screen B",
  media/volume) matched before the LLM; same HITL gate applies.
- [x] 5.2 Small decider (rules → small local model) for: is-this-for-me, needs-confirmation,
  tool-vs-chat. Interface mirrors Freefall's `decide/base.py`.
- [ ] deferred: see README (why) 5.3 Streaming tool execution: begin read-only tools as soon as their args are complete.
- [x] 5.4 Latency clocks + `python -m evals.bench` offline benchmark committed as a table.

### Phase 6 — Integrations & reach (M–L)
- [x] interface + fake; real instance needs human 6.1 Home Assistant MCP/REST tool (lights, TV, screens on other devices).
- [x] interfaces + fakes; real connectors need human 6.2 Calendar/email read tools via existing MCP connectors, read-only by default.
- [x] 6.3 Expose this assistant as an **MCP server** (`assistant mcp`) with the same safety gate.
- [~] exclude list done; accessibility targeting needs human 6.4 Screen plugin v2: accessibility-based window targeting, per-app Private mode /
  exclude list (Freefall's `--exclude-app` idea).

### Phase 7 — Quality bar (ongoing)
- [x] 7.1 Red-team evals: indirect injection via files/web/MCP, exfil attempts, tool-loop abuse.
- [x] 7.2 Scriptable `FakeProvider` (replace keyword-echo mock) for deterministic e2e tests.
- [ ] skipped (scope) 7.3 Coverage gate in CI; mutation-style spot checks on `tools/builtin.py` sandbox code.

## 5. Who builds what (cost control)

| Work type | Model | Why |
|---|---|---|
| Architecture, safety design, proactive policy, review of anything touching secrets/egress/shell | Opus/Sonnet (stronger) | Mistakes here are expensive and subtle |
| Mechanical implementation from a precise spec: CLI flags, doctor checks, CI YAML, docs, test boilerplate, config plumbing | **Haiku** | Cheap, fast, good enough when the spec is tight |
| Anything needing real hardware, accounts, permissions | You | Cannot be automated |

Rule: each Haiku task gets a spec with files to touch, acceptance tests, and "do not change
X". Every Haiku PR is reviewed by a stronger model before merge.

## 6. Suggested order
0 → 5.1 → 1 → 4 → 2 → 3 → 6 → 7. Rationale: Phase 0 and instant routing are quick wins; memory
and privacy make everything after them trustworthy; proactive and voice come once there is
something worth being proactive *about* and a ledger proving it is safe.

## 7. Success metrics
- p50 latency for instant intents < 50 ms; p50 first-token for LLM turns tracked per provider.
- Recall eval ≥ 85 % on the fixture set; fact-contradiction eval passes.
- 0 un-ledgered outbound requests (enforced by test).
- Proactive messages: ≤ 5/day default, dismissal rate < 30 %.
- Wake → first spoken word < 1.5 s on the local profile.

## Sources
- Freefall (local reference): `../freefall` README, SECURITY.md, `src/freefall/{decide,instant.py,safety,...}`
- [isair/jarvis](https://github.com/isair/jarvis), [Stanford OpenJarvis](https://scalingintelligence.stanford.edu/blogs/openjarvis),
  [PanPenek/JarvisAi](https://github.com/PanPenek/JarvisAi), [IDUS](https://github.com/Nanda070/IDUS)
- [Home Assistant: fully local voice assistant](https://www.home-assistant.io/docs/assist/voice_remote_local_assistant/),
  [Wyoming protocol](https://www.home-assistant.io/integrations/wyoming/)
- [Mem0 vs Letta](https://vectorize.io/articles/mem0-vs-letta),
  [agent memory frameworks 2026](https://atlan.com/know/best-ai-agent-memory-frameworks-2026/)
