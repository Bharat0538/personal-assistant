"""Command-line chat interface for the personal assistant."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable, Optional

from assistant.doctor import format_report, has_failures, run_doctor
from assistant.llm import create_provider
from assistant.memory import Memory
from assistant.orchestrator import Orchestrator
from tools.registry import ToolRegistry
from tools.builtin import (
    CalculatorTool,
    WebSearchTool,
    FilesystemTool,
    SystemCommandTool,
)
from config.settings import load_settings, BASE_DIR


def _prompt_tool_confirmation(name: str, args: dict[str, Any]) -> bool:
    """Interactive HITL confirmation prompt for side-effecting tools."""
    formatted = json.dumps(args, ensure_ascii=False)
    try:
        answer = input(f"\n[confirm] Allow tool '{name}' with {formatted}? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}


def build_orchestrator(
    settings,
    *,
    confirm_tool: Callable[[str, dict[str, Any]], bool] | None = None,
    confirm_commands_override: bool | None = None,
) -> Orchestrator:
    """Wire up provider, memory, tools and plugins from settings."""
    provider_kwargs: dict[str, Any] = {
        "api_key": settings.llm.api_key,
        "temperature": settings.llm.temperature,
        "max_tokens": settings.llm.max_tokens,
    }
    base_url = getattr(settings.llm, "base_url", "")
    if base_url:
        provider_kwargs["base_url"] = base_url

    provider = create_provider(
        settings.llm.provider,
        settings.llm.model,
        **provider_kwargs,
    )

    memory = Memory(settings.memory.db_path)

    from assistant.privacy import (
        EgressPolicy,
        PrivacyGuardedProvider,
        PrivacyLedger,
    )

    priv = settings.privacy
    policy = EgressPolicy(mode=priv.mode, allowed_providers=tuple(priv.allowed_providers))
    provider = PrivacyGuardedProvider(
        provider,
        settings.llm.provider,
        policy,
        PrivacyLedger(memory) if priv.ledger else None,
        redact=priv.redact,
        redact_pii=priv.redact_pii,
        base_url=base_url or "",
    )
    local_only = priv.mode == "local_only"

    retriever = None
    if settings.memory.recall_k > 0:
        from assistant.retrieval import MemoryRetriever

        retriever = MemoryRetriever(
            memory,
            k=settings.memory.recall_k,
            max_chars=settings.memory.recall_max_chars,
        )

    fact_extractor = None
    if settings.memory.auto_facts in {"rules", "llm"}:
        from assistant.facts import FactExtractor

        fact_extractor = FactExtractor(
            memory,
            mode=settings.memory.auto_facts,
            provider=provider if settings.memory.auto_facts == "llm" else None,
        )

    reg = ToolRegistry()
    reg.register(CalculatorTool())
    if settings.tools.web_search and not local_only:
        reg.register(
            WebSearchTool(
                provider=getattr(settings.tools, "search_provider", "auto")
            )
        )
    if settings.tools.filesystem:
        reg.register(
            FilesystemTool(
                root=str(BASE_DIR),
                max_file_bytes=getattr(settings.tools, "max_file_bytes", 262144),
            )
        )
    if settings.tools.system_commands:
        confirm_cmds = (
            confirm_commands_override
            if confirm_commands_override is not None
            else getattr(settings.tools, "confirm_commands", False)
        )
        reg.register(
            SystemCommandTool(
                allow_list=list(settings.tools.command_allow_list),
                requires_confirmation=confirm_cmds,
            )
        )

    from tools.reminders import ReminderStore, register_reminder_tools

    reminder_store = ReminderStore(settings.memory.db_path)
    register_reminder_tools(reg, reminder_store)

    # Load user plugins (each adds tools to the registry)
    if settings.plugins.enabled and local_only:
        # User plugins are arbitrary code that may make network calls, so local_only skips them.
        print(
            "[plugins] skipped: privacy.mode is 'local_only' (plugins may make network calls)",
            file=sys.stderr,
        )
    elif settings.plugins.enabled:
        from plugins.loader import PluginLoader

        loader = PluginLoader(settings.plugins.plugins_dir)
        report = loader.load_all(reg)
        if report.failed:
            for p in report.failed:
                print(f"[plugin] {p.name} failed to load: {p.error}", file=sys.stderr)
        if report.loaded:
            print("[plugins] loaded: " + ", ".join(p.name for p in report.loaded))

    # Connect configured MCP servers (if enabled)
    mcp_manager = None
    mcp_cfg = getattr(settings, "mcp", None)
    if mcp_cfg and mcp_cfg.enabled and mcp_cfg.servers and not local_only:
        from plugins.mcp_host import McpHostManager, McpServerConfig

        server_cfgs = [
            McpServerConfig(
                name=s.name,
                transport=s.transport,
                url=s.url,
                command=s.command,
                args=list(s.args),
                env=dict(s.env),
                allowed_tools=list(s.allowed_tools),
                blocked_tools=list(s.blocked_tools),
                requires_confirmation=s.requires_confirmation,
                enabled=s.enabled,
            )
            for s in mcp_cfg.servers
        ]
        mcp_manager = McpHostManager(server_cfgs)

        def _on_mcp_error(srv_name: str, exc: Exception) -> None:
            print(f"[mcp] {srv_name} failed to connect: {exc}", file=sys.stderr)

        registered = mcp_manager.register_all(reg, on_error=_on_mcp_error)
        for srv_name, tool_names in registered.items():
            print(f"[mcp] {srv_name}: {len(tool_names)} tool(s) loaded")

    proactive_runner = None
    proactive_engine = None
    proactive_bus = None
    if settings.proactive.enabled:
        from assistant.proactive import EventBus, ProactiveEngine, ProactiveRunner, Rule
        from assistant.proactive_store import ProactiveStore
        from tools.reminders import send_desktop_notification

        proactive_engine = ProactiveEngine(
            [Rule.from_dict(r) for r in settings.proactive.rules],
            send_desktop_notification,
            run_tool=lambda name, args: reg.run(name, **args),
            act_tools=set(settings.proactive.act_tools),
            tool_requires_confirmation=lambda n: (
                (t := reg.get(n)) is None or t.requires_confirmation
            ),
            store=ProactiveStore(settings.memory.db_path),
            footer=settings.proactive.show_why_footer,
        )
        # Runtime bus: a bad event is dropped and logged rather than crashing a poller.
        proactive_bus = EventBus(strict=False)
        proactive_engine.attach(proactive_bus)
        proactive_runner = ProactiveRunner(proactive_bus, settings.proactive.interval_s)
        proactive_runner.start()
    integ = getattr(settings, "integrations", None)
    if integ is not None and integ.homeassistant_enabled and integ.homeassistant_url:
        from tools.homeassistant import HttpHAClient, register_home_assistant

        token = os.environ.get(integ.homeassistant_token_env, "")
        try:
            ha_client = HttpHAClient(
                integ.homeassistant_url, token, allow_remote=integ.homeassistant_allow_remote
            )
            register_home_assistant(reg, ha_client)
        except ValueError as exc:
            print(f"[homeassistant] not registered: {exc}", file=sys.stderr)

    from assistant.clocks import LatencyRecorder
    from assistant.decider import ModelDecider, RuleDecider
    from assistant.instant import match_instant

    routing = getattr(settings, "routing", None)
    decider = None
    if routing is not None and routing.decider == "rules":
        decider = RuleDecider()
    elif routing is not None and routing.decider == "model":
        decider = ModelDecider(provider)
    latency = LatencyRecorder() if routing is not None and routing.latency else None

    orch = Orchestrator(
        provider=provider,
        memory=memory,
        tools=reg,
        system_prompt=settings.assistant.system_prompt,
        max_history=settings.memory.max_conversation_history,
        summarize_threshold=getattr(settings.memory, "summarize_threshold", 20),
        temperature=settings.llm.temperature,
        max_tokens=settings.llm.max_tokens,
        confirm_tool=confirm_tool,
        retriever=retriever,
        fact_extractor=fact_extractor,
        instant_router=(
            (lambda text, now: match_instant(text, now, calculator=None))
            if routing is None or routing.instant
            else None
        ),
        decider=decider,
        latency=latency,
    )
    orch._mcp_manager = mcp_manager  # type: ignore[attr-defined]
    orch._ledger = provider.ledger  # type: ignore[attr-defined]
    orch._proactive = proactive_runner  # type: ignore[attr-defined]
    orch._proactive_engine = proactive_engine  # type: ignore[attr-defined]
    orch._proactive_bus = proactive_bus  # type: ignore[attr-defined]
    # Reminders were stored but never fired; start the poller here so CLI and web both get it.
    from tools.reminders import ReminderScheduler

    reminder_scheduler = ReminderScheduler(reminder_store)
    if proactive_bus is not None:
        from tools.reminders import ReminderBridge

        reminder_scheduler.on_fire = ReminderBridge(proactive_bus, then=reminder_scheduler.on_fire)
    reminder_scheduler.start()
    orch._reminder_scheduler = reminder_scheduler  # type: ignore[attr-defined]
    return orch


def print_help() -> None:
    print("\nCommands:")
    print("  /help           Show this help message")
    print("  /history        Show recent conversation history")
    print("  /search <query> Full-text search across saved history")
    print("  /compact        Compact older session turns into a summary")
    print("  /privacy        Show what was sent to cloud LLMs today (metadata only)")
    print("  /usage          Show token usage and estimated cost for this session")
    print("  /reminders      List pending local reminders")
    print("  /clear          Clear conversation history")
    print("  /sessions       List all sessions")
    print("  /switch <id>    Switch to a different session")
    print("  /fact <k> <v>   Remember a fact about the user")
    print("  /facts          List remembered user facts")
    print("  /forget <k>     Remove a remembered fact")
    print("  /reflect        Run nightly reflection now (summary, merge/expire facts, open loops)")
    print("  /loops          List open loops found in past messages")
    print("  /latency        Show per-stage latency (needs routing.latency: true)")
    print("  /triggers       Proactive rules: list | why | mute | unmute | snooze | off | on | dismiss | acted")
    print("  /quit           Exit the assistant")
    print("  (anything else) Chat with the assistant\n")


def _handle_slash_command(
    user_input: str,
    orch: Orchestrator,
    session_id: str,
) -> tuple[bool, str]:
    """Handle a slash command. Returns (should_continue, new_session_id)."""
    if user_input == "/quit":
        print("Goodbye!")
        return False, session_id
    if user_input == "/help":
        print_help()
        return True, session_id
    if user_input == "/history":
        for m in orch.get_history(session_id):
            print(f"  {m['role']}: {m['content']}")
        return True, session_id
    if user_input.startswith("/search "):
        query = user_input.split(" ", 1)[1].strip()
        if not query:
            print("Usage: /search <query>")
        else:
            matches = orch.memory.search_history(query, limit=10)
            if not matches:
                print(f"No matches found for '{query}'.")
            else:
                for m in matches:
                    print(f"  [{m['session_id']}] {m['role']}: {m['content']}")
        return True, session_id
    if user_input == "/privacy":
        ledger = getattr(orch, "_ledger", None)
        rows = ledger.summary() if ledger else []
        if not rows:
            print("Nothing has left this machine today (no cloud LLM requests logged).")
        for r in rows:
            print(
                f"  {r['provider']}/{r['model']}: {r['requests']} request(s), "
                f"{r['bytes_sent']} bytes, {r['redactions']} redaction(s)"
                + (f", {r['blocked']} blocked" if r["blocked"] else "")
            )
        return True, session_id
    if user_input == "/usage":
        stats = orch.memory.get_usage_summary(session_id=session_id)
        print(
            f"Session '{session_id}' usage: {stats['calls']} call(s), "
            f"{stats['total_tokens']} tokens "
            f"(in={stats['uncached_input']}, cache_read={stats['cache_read']}, "
            f"cache_write={stats['cache_write']}, out={stats['output']}), "
            f"est. cost=${stats['cost_usd']:.6f}"
        )
        return True, session_id
    if user_input == "/compact":
        compacted = orch.compact_session(session_id, keep_recent=2)
        if compacted:
            print("Session history compacted into summary.")
        else:
            print("Not enough unsummarized messages to compact yet.")
        return True, session_id
    if user_input == "/triggers" or user_input.startswith("/triggers "):
        _triggers_command(orch, user_input[len("/triggers"):].strip())
        return True, session_id
    if user_input == "/reminders":
        res = orch.tools.run("list_reminders", status="pending")
        print(res.output if res.ok else f"[error] {res.error}")
        return True, session_id
    if user_input == "/clear":
        orch.clear_history(session_id)
        print("History cleared.")
        return True, session_id
    if user_input == "/sessions":
        for s in orch.memory.list_sessions():
            print(f"  {s['session_id']} — {s['title']} (updated {s['updated_at']})")
        return True, session_id
    if user_input.startswith("/switch "):
        new_id = user_input.split(" ", 1)[1].strip()
        print(f"Switched to session: {new_id}")
        return True, new_id
    if user_input.startswith("/fact "):
        parts = user_input.split(" ", 2)
        if len(parts) < 3:
            print("Usage: /fact <key> <value>")
        else:
            key, value = parts[1], parts[2]
            orch.memory.set_fact(key, value)
            print(f"Remembered {key} = {value}")
        return True, session_id
    if user_input == "/facts":
        facts = orch.memory.get_all_facts()
        if not facts:
            print("No remembered facts.")
        else:
            for k, v in facts.items():
                print(f"  {k}: {v}")
        return True, session_id
    if user_input == "/reflect":
        from datetime import datetime, timezone

        from assistant.reflection import nightly_reflection

        rep = nightly_reflection(orch.memory, datetime.now(timezone.utc))
        print(
            f"Reflection for {rep['day']}: {rep['messages']} message(s), "
            f"{rep['open_loops_added']} new open loop(s), "
            f"archived facts: {rep['facts_archived'] or 'none'}, "
            f"expired facts: {rep['facts_expired'] or 'none'}"
        )
        return True, session_id
    if user_input == "/latency":
        rec = orch.latency
        if rec is None:
            print("Latency tracking is off. Set routing.latency: true in config.yaml.")
        elif not rec.summary():
            print("No latency samples yet.")
        else:
            for name, st in rec.summary().items():
                print(f"  {name:<8} n={int(st['count'])} p50={st['p50_ms']} ms p95={st['p95_ms']} ms")
        return True, session_id
    if user_input == "/loops":
        from assistant.reflection import list_open_loops

        loops = list_open_loops(orch.memory)
        if not loops:
            print("No open loops.")
        for lp in loops:
            print(f"  #{lp['id']} [{lp['session_id']}] {lp['text']}")
        return True, session_id
    if user_input.startswith("/forget "):
        key = user_input.split(" ", 1)[1].strip()
        if not key:
            print("Usage: /forget <key>")
        elif orch.memory.remove_fact(key):
            print(f"Forgot {key}")
        else:
            print(f"No fact found for '{key}'")
        return True, session_id
    return True, session_id


_REASON_TEXT = {
    "fired": "matched and delivered",
    "downgraded": "act downgraded to notify: the tool is not allowed to run unattended",
    "disabled": "rule is off (/triggers on to re-enable)",
    "muted": "rule is muted (/triggers unmute to change)",
    "quiet_hours": "inside quiet_hours",
    "cooldown": "inside cooldown_s",
    "daily_cap": "max_per_day reached today",
    "digest_only": "two dismissals: digest only",
    "min_gap": "min_gap_s shared with the rule's group",
    "expired": "event was older than expires_s",
    "missing_source": "a required source is not available",
}


def _parse_span(text: str) -> int:
    """'90s', '30m', '2h' or '1d' to seconds. Raises ValueError on anything else."""
    text = text.strip().lower()
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if len(text) < 2 or text[-1] not in units or not text[:-1].isdigit():
        raise ValueError(f"expected a duration like 30m, 2h or 1d, got '{text}'")
    return int(text[:-1]) * units[text[-1]]


def _triggers_command(orch: Orchestrator, arg: str) -> None:
    """/triggers [list|why [rule]|mute <rule> [days]|unmute|snooze <rule> <span>|off|on|dismiss|acted <rule>]."""
    from assistant.proactive import Event

    engine = getattr(orch, "_proactive_engine", None)
    bus = getattr(orch, "_proactive_bus", None)
    if engine is None:
        print("Proactive triggers are off. Set proactive.enabled: true in config.yaml to use them.")
        return
    parts = arg.split()
    sub = parts[0].lower() if parts else "list"
    args = parts[1:]

    def need_rule() -> str | None:
        if not args:
            print(f"Usage: /triggers {sub} <rule>")
            return None
        if args[0] not in engine.rules:
            print(f"No rule '{args[0]}' in config.yaml.")
            return None
        return args[0]

    try:
        if sub == "list":
            rows = engine.rule_status()
            if not rows:
                print("No proactive rules are configured in config.yaml.")
            for r in rows:
                notes = []
                if r["muted_until"]:
                    notes.append(f"muted until {r['muted_until'][:16]}")
                if r["digest_only"]:
                    notes.append("digest only")
                print(
                    f"  {r['id']:<16} {'on' if r['enabled'] else 'off':<4} mode={r['mode']} "
                    f"priority={r['priority']} fired_today={r['fired_today']} "
                    f"last={(r['last_fired'] or '-')[:16]} dismissals={r['dismissals']:g}"
                    + (f" [{'; '.join(notes)}]" if notes else "")
                )
        elif sub == "why":
            rule_id = args[0] if args else None
            rows = engine.recent_decisions(20, rule_id)
            if not rows:
                print("No trigger decisions yet.")
            for r in rows:
                verb = "fired" if r["decision"] == "fire" else "skipped"
                print(
                    f"  {r['ts'][:16]} {verb}: rule {r['rule_id']} on {r['event_type']} "
                    f"-> {r['reason_code']} ({_REASON_TEXT.get(r['reason_code'], r['reason_code'])})"
                )
        elif sub == "mute":
            rid = need_rule()
            if rid:
                days = float(args[1]) if len(args) > 1 else 7.0
                engine.mute(rid, days)
                print(f"Muted {rid} for {days:g} day(s).")
        elif sub == "unmute":
            rid = need_rule()
            if rid:
                engine.unmute(rid)
                print(f"Unmuted {rid}.")
        elif sub == "snooze":
            rid = need_rule()
            if rid:
                if len(args) < 2:
                    print("Usage: /triggers snooze <rule> <span>, for example 2h")
                else:
                    engine.snooze(rid, _parse_span(args[1]))
                    print(f"Snoozed {rid} for {args[1]}.")
        elif sub in {"off", "on"}:
            rid = need_rule()
            if rid:
                engine.set_enabled(rid, sub == "on")
                print(f"Rule {rid} is now {sub}.")
        elif sub in {"dismiss", "acted"}:
            rid = need_rule()
            if rid and bus is not None:
                bus.publish(Event("UserFeedback", {"rule_id": rid, "action": {"dismiss": "dismissed"}.get(sub, sub)}))
                print(f"Recorded '{sub}' for {rid}.")
        else:
            print("Usage: /triggers [list | why [rule] | mute <rule> [days] | unmute <rule> | "
                  "snooze <rule> <span> | off <rule> | on <rule> | dismiss <rule> | acted <rule>]")
    except ValueError as exc:
        print(f"[triggers] {exc}")


def _print_fact_changes(orch: Orchestrator) -> None:
    for ch in getattr(orch, "last_fact_changes", []) or []:
        old = f" (was {ch['old']})" if ch.get("old") is not None else ""
        print(f"[facts] {ch['op']} {ch['key']} = {ch['new']}{old}")


def _is_slash_command(text: str) -> bool:
    return text in {
        "/quit",
        "/help",
        "/history",
        "/clear",
        "/sessions",
        "/facts",
        "/usage",
        "/privacy",
        "/compact",
        "/reminders",
        "/reflect",
        "/loops",
        "/latency",
    } or text.startswith(("/switch ", "/fact ", "/forget ", "/search ", "/triggers "))


def _run_mcp_server(settings) -> int:
    import contextlib

    from assistant.mcp_server import McpServer, serve_stdio

    # Setup prints (plugin/MCP status) must not pollute the protocol on stdout.
    with contextlib.redirect_stdout(sys.stderr):
        orch = build_orchestrator(settings, confirm_tool=None)
    try:
        serve_stdio(McpServer(orch.tools), sys.stdin, sys.stdout)
    finally:
        stop_reminder_scheduler(orch)
        stop_proactive_runner(orch)
        mgr = getattr(orch, "_mcp_manager", None)
        if mgr is not None:
            mgr.close()
        orch.memory.close()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Personal Assistant CLI")
    parser.add_argument("--session", default="default", help="Session ID")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument(
        "--confirm-tools",
        action="store_true",
        help="Prompt before executing system commands",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable streaming output in text mode",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Conversation mode: listen with microphone, reply aloud",
    )
    parser.add_argument(
        "--speak",
        action="store_true",
        help="Text mode but speak assistant replies aloud (TTS)",
    )
    parser.add_argument(
        "--tts-engine",
        default=None,
        help="TTS engine to use: auto | pyttsx3 | say",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Check the local setup (Python, provider key names, DB, FTS5, plugins) and exit",
    )
    parser.add_argument(
        "--mcp-server",
        action="store_true",
        help="Serve this assistant's tools over MCP (stdio). Confirmation-gated tools are not exposed.",
    )
    args = parser.parse_args(argv)

    settings = (
        load_settings(config_path=args.config)
        if args.config is not None
        else load_settings()
    )
    if args.doctor:
        results = run_doctor(settings)
        print(format_report(results))
        return 1 if has_failures(results) else 0

    if args.mcp_server:
        return _run_mcp_server(settings)

    orch = build_orchestrator(
        settings,
        confirm_tool=_prompt_tool_confirmation,
        confirm_commands_override=True if args.confirm_tools else None,
    )
    session_id = args.session
    speak_enabled = args.speak or settings.voice.enabled
    voice_mode = args.voice
    stream_enabled = getattr(settings.llm, "streaming", True) and not args.no_stream
    tts_engine = args.tts_engine or settings.voice.tts_engine

    print(f"=== {settings.assistant.name} ===")
    print(f"Session: {session_id}")
    print(f"LLM provider: {settings.llm.provider} ({settings.llm.model})")
    if voice_mode:
        print("Mode: voice (speak your request; say 'quit' to exit)")
    elif speak_enabled:
        print("Mode: text + speech output")
    print("Type /help for commands. Type /quit to exit.\n")

    try:
        if voice_mode:
            return _voice_loop(orch, settings, session_id, tts_engine)
        return _text_loop(
            orch,
            settings,
            session_id,
            speak_enabled,
            tts_engine,
            stream_enabled=stream_enabled,
        )
    finally:
        stop_reminder_scheduler(orch)
        stop_proactive_runner(orch)
        mcp_mgr = getattr(orch, "_mcp_manager", None)
        if mcp_mgr is not None:
            mcp_mgr.close()
        orch.memory.close()


def stop_reminder_scheduler(orch: Orchestrator) -> None:
    """Stop the reminder poller started by build_orchestrator, if any."""
    sched = getattr(orch, "_reminder_scheduler", None)
    if sched is not None:
        sched.stop()


def stop_proactive_runner(orch: Orchestrator) -> None:
    """Stop the proactive TimeTick thread (joins it, bounded) if proactive is enabled."""
    runner = getattr(orch, "_proactive", None)
    if runner is not None:
        runner.stop()


def _text_loop(
    orch: Orchestrator,
    settings,
    session_id: str,
    speak_enabled: bool,
    tts_engine: Optional[str],
    *,
    stream_enabled: bool = True,
) -> int:
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if _is_slash_command(user_input):
            should_continue, session_id = _handle_slash_command(
                user_input, orch, session_id
            )
            if not should_continue:
                break
            continue

        # Normal chat turn
        print(f"{settings.assistant.name}: ", end="", flush=True)
        try:
            if stream_enabled:
                emitted = {"any": False}

                def _on_delta(chunk: str) -> None:
                    emitted["any"] = True
                    print(chunk, end="", flush=True)

                reply = orch.run_stream(
                    user_input, session_id=session_id, on_text_delta=_on_delta
                )
                if emitted["any"]:
                    print()
                else:
                    print(reply)
            else:
                reply = orch.run(user_input, session_id=session_id)
                print(reply)
        except Exception as exc:  # noqa: BLE001
            print(f"\n[error] {type(exc).__name__}: {exc}")
            continue
        _print_fact_changes(orch)

        if speak_enabled:
            from ui.voice import speak

            speak(reply, engine=tts_engine)
    return 0


def _voice_loop(
    orch: Orchestrator,
    settings,
    session_id: str,
    tts_engine: Optional[str],
) -> int:
    from ui.voice import listen, speak, VoiceError

    while True:
        try:
            user_input = listen()
        except VoiceError as exc:
            print(f"[voice] {exc}")
            print("Falling back to text input. Type /quit to exit.")
            return _text_loop(orch, settings, session_id, True, tts_engine)
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break

        user_input = user_input.strip()
        if not user_input:
            continue
        print(f"You (voice): {user_input}")

        if user_input.lower() in {"quit", "exit", "goodbye"}:
            print("Goodbye!")
            break

        if _is_slash_command(user_input):
            should_continue, session_id = _handle_slash_command(
                user_input, orch, session_id
            )
            if not should_continue:
                break
            continue

        try:
            reply = orch.run(user_input, session_id=session_id)
        except Exception as exc:  # noqa: BLE001
            print(f"[error] {type(exc).__name__}: {exc}")
            continue
        print(f"{settings.assistant.name}: {reply}")
        _print_fact_changes(orch)
        speak(reply, engine=tts_engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
