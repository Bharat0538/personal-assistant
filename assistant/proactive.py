"""Proactive engine: events -> rules -> notify / ask / act, with anti-nag limits.

Design rules (see docs/CODEBASE_REVIEW.md, "Event and hook design"):

* Off unless ``proactive.enabled`` is true.
* Default mode is ``notify``. ``ask`` notifies and waits for the user. ``act``
  runs a tool, but ONLY if the tool is on the rule-level ``act_tools`` allow-list
  in config AND the tool does not require confirmation; otherwise the rule is
  downgraded to ``notify``. Proactive code can therefore never bypass HITL.
* Every rule has quiet hours, a cooldown, and a per-day cap. Repeated
  two live dismissals explain once that the rule stays on, and three mute it (anti-nag).
* ``decide()`` returns a Decision with a reason code and never has side effects
  beyond the decision log. ``dispatch`` delivers what was decided.
* Anti-nag state and the decision log persist in SQLite (``ProactiveStore``).
* Event payloads are labels and IDs. Event-supplied text is sanitised before it
  is shown.
* Time is injected (``clock``) so everything is testable with a fake clock.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, time as dtime, timedelta
from typing import Any, Callable

from assistant.events import UnknownEventError, sanitize_text, spec_for, validate_event
from assistant.proactive_store import ProactiveStore

log = logging.getLogger(__name__)

NOTIFY, ASK, ACT = "notify", "ask", "act"
_MODES = {NOTIFY, ASK, ACT}
PRIORITIES = ("low", "normal", "high")
DISMISS_LIMIT = 3  # dismissals before a rule is muted
SUPPRESS_DAYS = 7
DIGEST_LIMIT = 2  # live dismissals before the user is told once that the rule is being watched
DISMISS_WINDOW_DAYS = 7  # dismissals older than this stop counting
IGNORED_WEIGHT = 0.5  # an ignored notification counts as half a dismissal
DEFAULT_SOURCES = frozenset({"clock", "reminders"})
WHY_FOOTER = "why: rule {rule} \u00b7 /triggers"

# Reason codes recorded for every decision (IMP-34).
FIRED = "fired"
DOWNGRADED = "downgraded"
DISABLED = "disabled"
MUTED = "muted"
QUIET = "quiet_hours"
COOLDOWN = "cooldown"
DAILY_CAP = "daily_cap"
MIN_GAP = "min_gap"
EXPIRED = "expired"
MISSING_SOURCE = "missing_source"

FIRE, SKIP = "fire", "skip"

_RULE_KEYS = frozenset(
    {
        "id",
        "on",
        "say",
        "mode",
        "at",
        "match",
        "tool",
        "args",
        "quiet_hours",
        "cooldown_s",
        "max_per_day",
        "priority",
        "group",
        "min_gap_s",
        "expires_s",
        "why",
        "requires",
    }
)
_GROUP_RE = re.compile(r"^[A-Za-z0-9_.-]{0,40}$")
_SOURCE_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


@dataclass
class Event:
    type: str  # e.g. "TimeTick", "ReminderDue", "UserFeedback"
    payload: dict[str, Any] = field(default_factory=dict)
    ts: datetime | None = None


class EventBus:
    def __init__(self, *, strict: bool = True) -> None:
        """``strict`` raises on unknown types or undeclared fields (tests).
        With ``strict=False`` such events are dropped and logged (runtime)."""
        self._subs: dict[str, list[Callable[[Event], None]]] = defaultdict(list)
        self.strict = strict
        self.dropped = 0
        self.handler_errors = 0

    def subscribe(self, event_type: str, handler: Callable[[Event], None]) -> None:
        self._subs[event_type].append(handler)

    def publish(self, event: Event) -> None:
        try:
            validate_event(event.type, event.payload)
        except ValueError as exc:
            if self.strict:
                raise
            self.dropped += 1
            # Log the exception type only, never the payload.
            log.warning("proactive event dropped: %s", type(exc).__name__)
            return
        for h in list(self._subs.get(event.type, [])) + list(self._subs.get("*", [])):
            try:
                h(event)
            except Exception as exc:  # noqa: BLE001 - one bad handler must not stop others
                self.handler_errors += 1
                log.warning(
                    "proactive handler %s failed: %s",
                    getattr(h, "__qualname__", "handler"),
                    type(exc).__name__,
                )


def _parse_hhmm(s: str) -> dtime:
    h, m = s.strip().split(":")
    return dtime(int(h), int(m))


def _parse_quiet(spec: str) -> tuple[dtime, dtime]:
    try:
        a, b = spec.split("-")
        return _parse_hhmm(a), _parse_hhmm(b)
    except ValueError as exc:
        raise ValueError(f"quiet_hours must look like HH:MM-HH:MM, got '{spec}'") from exc


def _int_field(rid: str, d: dict[str, Any], key: str, default: int) -> int:
    try:
        value = int(d.get(key, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"rule '{rid}': '{key}' must be an integer") from exc
    if value < 0:
        raise ValueError(f"rule '{rid}': '{key}' must be >= 0")
    return value


@dataclass
class Rule:
    id: str
    on: str  # event type
    say: str = ""  # message template, formatted with event payload
    mode: str = NOTIFY
    at: str = ""  # "HH:MM" - for TimeTick rules, fire once per day at/after this time
    match: dict[str, Any] = field(default_factory=dict)  # payload equality filters
    tool: str = ""  # for mode=act
    args: dict[str, Any] = field(default_factory=dict)
    quiet_hours: str = ""  # "22:00-07:00"
    cooldown_s: int = 0
    max_per_day: int = 5
    priority: str = "low"  # low | normal | high
    group: str = ""  # rules in one group share min_gap_s
    min_gap_s: int = 0
    expires_s: int = 0  # 0 = never; otherwise an older event is dropped as stale
    why: str = ""  # human reason shown by /triggers
    requires: list[str] = field(default_factory=list)  # source names that must exist

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Rule":
        if not isinstance(d, dict):
            raise ValueError("rule must be a mapping")
        if not d.get("id") or not d.get("on"):
            raise ValueError("rule needs 'id' and 'on'")
        rid = str(d["id"])
        try:
            spec_for(str(d["on"]))
        except UnknownEventError as exc:
            raise ValueError(f"rule '{rid}': unknown event type '{d['on']}'") from exc
        unknown = sorted(str(k) for k in set(d) - _RULE_KEYS)
        if unknown:
            raise ValueError(f"rule '{rid}': unknown key(s): {', '.join(unknown)}")
        mode = str(d.get("mode", NOTIFY)).lower()
        if mode not in _MODES:
            raise ValueError(f"rule '{rid}': invalid mode '{mode}'")
        priority = str(d.get("priority", "low")).lower()
        if priority not in PRIORITIES:
            raise ValueError(f"rule '{rid}': priority must be one of low, normal, high")
        at = str(d.get("at", ""))
        if at:
            try:
                _parse_hhmm(at)
            except ValueError as exc:
                raise ValueError(f"rule '{rid}': 'at' must be HH:MM") from exc
        quiet = str(d.get("quiet_hours", ""))
        if quiet:
            _parse_quiet(quiet)
        say = str(d.get("say", ""))
        if say:
            try:
                say.format_map(_SafeFormat(_SAMPLE_PAYLOAD))
            except Exception as exc:  # noqa: BLE001 - any format error is a config error
                raise ValueError(f"rule '{rid}': say template is invalid ({type(exc).__name__})") from exc
        group = str(d.get("group", ""))
        if not _GROUP_RE.match(group):
            raise ValueError(f"rule '{rid}': group must be up to 40 letters, digits, '_', '.' or '-'")
        requires = d.get("requires") or []
        if not isinstance(requires, list) or not all(
            isinstance(s, str) and _SOURCE_RE.match(s) for s in requires
        ):
            raise ValueError(f"rule '{rid}': requires must be a list of source names")
        return Rule(
            id=rid,
            on=str(d["on"]),
            say=say,
            mode=mode,
            at=at,
            match=dict(d.get("match") or {}),
            tool=str(d.get("tool", "")),
            args=dict(d.get("args") or {}),
            quiet_hours=quiet,
            cooldown_s=_int_field(rid, d, "cooldown_s", 0),
            max_per_day=_int_field(rid, d, "max_per_day", 5),
            priority=priority,
            group=group,
            min_gap_s=_int_field(rid, d, "min_gap_s", 0),
            expires_s=_int_field(rid, d, "expires_s", 0),
            why=sanitize_text(d.get("why", ""), 200),
            requires=list(requires),
        )


@dataclass(frozen=True)
class Decision:
    rule_id: str
    action: str  # "fire" or "skip"
    mode: str  # effective mode when firing, "" when skipped
    reason: str  # reason code

    @property
    def fired(self) -> bool:
        return self.action == FIRE


def in_quiet_hours(spec: str, now: datetime) -> bool:
    if not spec:
        return False
    start, end = _parse_quiet(spec)
    t = now.time()
    if start <= end:
        return start <= t < end
    return t >= start or t < end  # wraps midnight


class _SafeFormat(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


_SAMPLE_PAYLOAD = {"id": 0, "title": "sample", "due_at": "sample"}


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


class ProactiveEngine:
    def __init__(
        self,
        rules: list[Rule],
        notify: Callable[[str, str], None],
        *,
        clock: Callable[[], datetime] = datetime.now,
        run_tool: Callable[[str, dict[str, Any]], Any] | None = None,
        act_tools: set[str] | None = None,
        tool_requires_confirmation: Callable[[str], bool] | None = None,
        store: ProactiveStore | None = None,
        footer: bool = False,
        sources: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.rules = {r.id: r for r in rules}
        self.notify = notify
        self.clock = clock
        self.run_tool = run_tool
        self.act_tools = set(act_tools or ())
        self._needs_confirm = tool_requires_confirmation or (lambda _n: True)
        self.store = store
        self.footer = footer
        self.sources = frozenset(sources) if sources is not None else DEFAULT_SOURCES
        self._lock = threading.RLock()
        self._last_fired: dict[str, datetime] = {}
        self._fired_today: dict[str, tuple[str, int]] = {}  # rule -> (date, count)
        self._dismiss_events: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        self._suppressed_until: dict[str, datetime] = {}
        self._at_done: dict[str, str] = {}  # rule -> date already fired for `at`
        self._off: set[str] = set()  # rules switched off with /triggers off
        self._dismiss_explained: set[str] = set()
        self._mute_explained: dict[str, str] = {}  # rule -> mute end already explained
        self._recent: deque[dict[str, str]] = deque(maxlen=500)  # in-memory log
        self._last_logged: dict[str, tuple[str, str]] = {}  # rule -> last (action, reason) logged
        self.pending_asks: list[dict[str, str]] = []
        if store is not None:
            self._load(store.load_state())

    def attach(self, bus: EventBus) -> None:
        bus.subscribe("*", self.handle)

    # -- persistence ----------------------------------------------------- #
    def _load(self, rows: dict[str, dict[str, Any]]) -> None:
        for rid, row in rows.items():
            if row.get("last_fired"):
                self._last_fired[rid] = datetime.fromisoformat(row["last_fired"])
            if row.get("fired_day"):
                self._fired_today[rid] = (row["fired_day"], int(row["fired_today"]))
            self._dismiss_events[rid] = [
                (datetime.fromisoformat(t), float(w))
                for t, w in json.loads(row.get("dismiss_events") or "[]")
            ]
            if row.get("suppressed_until"):
                self._suppressed_until[rid] = datetime.fromisoformat(row["suppressed_until"])
            if row.get("at_done"):
                self._at_done[rid] = row["at_done"]
            if not row.get("enabled", 1):
                self._off.add(rid)
            if row.get("dismiss_explained"):
                self._dismiss_explained.add(rid)
            if row.get("mute_explained"):
                self._mute_explained[rid] = row["mute_explained"]

    def _persist(self, rid: str) -> None:
        if self.store is None:
            return
        day, count = self._fired_today.get(rid, ("", 0))
        self.store.save_state(
            rid,
            {
                "last_fired": _iso(self._last_fired.get(rid)),
                "fired_day": day,
                "fired_today": count,
                "dismiss_events": json.dumps(
                    [[t.isoformat(), w] for t, w in self._dismiss_events.get(rid, [])]
                ),
                "suppressed_until": _iso(self._suppressed_until.get(rid)),
                "at_done": self._at_done.get(rid, ""),
                "enabled": 0 if rid in self._off else 1,
                "dismiss_explained": 1 if rid in self._dismiss_explained else 0,
                "mute_explained": self._mute_explained.get(rid, ""),
            },
        )

    def _record(self, decision: Decision, event: Event, now: datetime) -> None:
        # Fires are always logged. A repeated identical skip (for example a cooldown checked on every
        # tick) is logged once until the state changes. Only rule id, event type, decision, reason
        # code and time are stored, never payload text.
        key = (decision.action, decision.reason)
        if decision.fired:
            self._last_logged.pop(decision.rule_id, None)
        elif self._last_logged.get(decision.rule_id) == key:
            return
        else:
            self._last_logged[decision.rule_id] = key
        row = {
            "rule_id": decision.rule_id,
            "event_type": event.type,
            "decision": decision.action,
            "reason_code": decision.reason,
            "ts": now.isoformat(),
        }
        self._recent.append(row)
        if self.store is not None:
            self.store.log_decision(
                row["rule_id"], row["event_type"], row["decision"], row["reason_code"], row["ts"]
            )

    def recent_decisions(self, limit: int = 20, rule_id: str | None = None) -> list[dict[str, str]]:
        with self._lock:
            if self.store is not None:
                return self.store.recent_decisions(limit, rule_id)
            rows = [r for r in self._recent if rule_id is None or r["rule_id"] == rule_id]
            return list(reversed(rows))[:limit]

    # -- anti-nag -------------------------------------------------------- #
    def dismiss(self, rule_id: str) -> None:
        with self._lock:
            msgs = self._add_dismissal(rule_id, 1.0)
        self._emit(msgs)

    def _emit(self, msgs: list[tuple[str, str]]) -> None:
        for title, text in msgs:
            self.notify(title, text)

    def _label(self, rid: str) -> str:
        rule = self.rules.get(rid)
        return sanitize_text((rule.why if rule and rule.why else rid), 80)

    def _live_dismissals(self, rid: str, now: datetime) -> float:
        """Sum of dismissal weights from the last DISMISS_WINDOW_DAYS days; older ones are pruned."""
        cutoff = now - timedelta(days=DISMISS_WINDOW_DAYS)
        kept = [(t, w) for t, w in self._dismiss_events.get(rid, []) if t >= cutoff]
        self._dismiss_events[rid] = kept
        return sum(w for _, w in kept)

    def _add_dismissal(self, rid: str, weight: float) -> list[tuple[str, str]]:
        """Record a dismissal and return the explanations to send once the lock is released."""
        now = self.clock()
        msgs: list[tuple[str, str]] = []
        self._dismiss_events[rid].append((now, weight))
        total = self._live_dismissals(rid, now)
        if total >= DISMISS_LIMIT:
            self._suppressed_until[rid] = now + timedelta(days=SUPPRESS_DAYS)
            self._dismiss_events[rid] = []
            until_key = self._suppressed_until[rid].isoformat()
            if self._mute_explained.get(rid) != until_key:
                self._mute_explained[rid] = until_key
                msgs.append(
                    (
                        "Assistant",
                        f"Muted {self._label(rid)} for {SUPPRESS_DAYS} days; "
                        f"/triggers unmute {rid} to change.",
                    )
                )
        elif total >= DIGEST_LIMIT and rid not in self._dismiss_explained:
            self._dismiss_explained.add(rid)
            msgs.append(
                (
                    "Assistant",
                    f"You've dismissed {self._label(rid)} twice. I'll keep it on; "
                    "/triggers can mute it or turn it off.",
                )
            )
        self._persist(rid)
        return msgs

    def _apply_feedback(self, event: Event) -> list[tuple[str, str]]:
        rid = str(event.payload.get("rule_id", ""))
        action = str(event.payload.get("action", ""))
        if rid not in self.rules:
            return []
        if action == "acted":
            self._dismiss_events[rid] = []
            self._dismiss_explained.discard(rid)
            self._persist(rid)
            return []
        if action == "dismissed":
            return self._add_dismissal(rid, 1.0)
        if action == "ignored":
            return self._add_dismissal(rid, IGNORED_WEIGHT)
        # "snoozed" changes state only through snooze(), which carries the duration.
        return []

    # -- user controls (state only, never config files) ------------------ #
    def _require(self, rid: str) -> None:
        if rid not in self.rules:
            raise KeyError(f"no rule '{rid}' in config")

    def mute(self, rule_id: str, days: float) -> None:
        with self._lock:
            self._require(rule_id)
            self._suppressed_until[rule_id] = self.clock() + timedelta(days=days)
            self._persist(rule_id)

    def snooze(self, rule_id: str, seconds: int) -> None:
        with self._lock:
            self._require(rule_id)
            self._suppressed_until[rule_id] = self.clock() + timedelta(seconds=seconds)
            self._persist(rule_id)

    def unmute(self, rule_id: str) -> None:
        with self._lock:
            self._require(rule_id)
            self._suppressed_until.pop(rule_id, None)
            self._dismiss_events[rule_id] = []
            self._dismiss_explained.discard(rule_id)
            self._persist(rule_id)

    def set_enabled(self, rule_id: str, enabled: bool) -> None:
        """Only rules already in config can exist here, so this cannot add a data flow."""
        with self._lock:
            self._require(rule_id)
            if enabled:
                self._off.discard(rule_id)
            else:
                self._off.add(rule_id)
            self._persist(rule_id)

    def rule_status(self) -> list[dict[str, Any]]:
        with self._lock:
            now = self.clock()
            today = now.date().isoformat()
            out: list[dict[str, Any]] = []
            for rule in self.rules.values():
                rid = rule.id
                day, count = self._fired_today.get(rid, ("", 0))
                until = self._suppressed_until.get(rid)
                dismissals = self._live_dismissals(rid, now)
                out.append(
                    {
                        "id": rid,
                        "enabled": rid not in self._off,
                        "mode": rule.mode,
                        "priority": rule.priority,
                        "fired_today": count if day == today else 0,
                        "last_fired": _iso(self._last_fired.get(rid)),
                        "muted_until": _iso(until) if until and until > now else None,
                        "dismissals": dismissals,
                    }
                )
            return out

    # -- decide ----------------------------------------------------------- #
    def _matches(self, rule: Rule, event: Event, now: datetime) -> bool:
        if rule.on != event.type:
            return False
        if any(event.payload.get(k) != v for k, v in rule.match.items()):
            return False
        if rule.at:
            today = now.date().isoformat()
            if self._at_done.get(rule.id) == today or now.time() < _parse_hhmm(rule.at):
                return False
        return True

    def decide(self, rule: Rule, event: Event, now: datetime) -> Decision:
        """Pure decision: no notification, no tool call, no counter change."""
        rid = rule.id

        def skip(reason: str) -> Decision:
            return Decision(rid, SKIP, "", reason)

        if rid in self._off:
            return skip(DISABLED)
        if rule.expires_s and event.ts is not None:
            if (self.clock() - event.ts).total_seconds() > rule.expires_s:
                return skip(EXPIRED)
        if self._suppressed_until.get(rid, now) > now:
            return skip(MUTED)
        if in_quiet_hours(rule.quiet_hours, now):
            return skip(QUIET)
        last = self._last_fired.get(rid)
        if last and (now - last).total_seconds() < rule.cooldown_s:
            return skip(COOLDOWN)
        day, count = self._fired_today.get(rid, ("", 0))
        if day == now.date().isoformat() and count >= rule.max_per_day:
            return skip(DAILY_CAP)
        if rule.requires and not set(rule.requires) <= self.sources:
            return skip(MISSING_SOURCE)
        if rule.group and rule.min_gap_s:
            peers = [
                self._last_fired[r.id]
                for r in self.rules.values()
                if r.group == rule.group and r.id in self._last_fired
            ]
            if peers and (now - max(peers)).total_seconds() < rule.min_gap_s:
                return skip(MIN_GAP)
        if rule.mode == ACT:
            ok = (
                self.run_tool is not None
                and rule.tool in self.act_tools
                and not self._needs_confirm(rule.tool)
            )
            if not ok:
                # Downgrade: never act outside the allow-list / HITL gate.
                return Decision(rid, FIRE, NOTIFY, DOWNGRADED)
            return Decision(rid, FIRE, ACT, FIRED)
        return Decision(rid, FIRE, rule.mode, FIRED)

    # -- main entry ------------------------------------------------------- #
    def handle(self, event: Event) -> list[str]:
        """Process one event; returns ids of rules that fired."""
        if event.type == "UserFeedback":
            with self._lock:
                msgs = self._apply_feedback(event)
            self._emit(msgs)
            return []
        now = event.ts or self.clock()
        plans: list[tuple[Rule, Decision]] = []
        # Phase 1 (under the lock): decide, log and commit counters. No callbacks here.
        with self._lock:
            for rule in list(self.rules.values()):
                if not self._matches(rule, event, now):
                    continue
                decision = self.decide(rule, event, now)
                self._record(decision, event, now)
                if decision.fired:
                    self._commit_firing(rule, now)
                    plans.append((rule, decision))
        # Phase 2 (lock released): notify and run tools, so a slow callback never blocks others.
        fired: list[str] = []
        for rule, decision in plans:
            try:
                self._dispatch(rule, event, decision)
            except Exception as exc:  # noqa: BLE001 - one rule must not stop the others
                log.warning("proactive rule %s failed: %s", rule.id, type(exc).__name__)
            fired.append(rule.id)
        return fired

    def _commit_firing(self, rule: Rule, now: datetime) -> None:
        """Count a firing before delivery, so anti-nag limits hold even if delivery fails."""
        self._last_fired[rule.id] = now
        day, count = self._fired_today.get(rule.id, ("", 0))
        today = now.date().isoformat()
        self._fired_today[rule.id] = (today, count + 1 if day == today else 1)
        if rule.at:
            self._at_done[rule.id] = today
        self._persist(rule.id)

    # -- dispatch --------------------------------------------------------- #
    def _say(self, title: str, body: str, rule: Rule) -> None:
        if self.footer:
            body = f"{body}\n{WHY_FOOTER.format(rule=rule.id)}"
        self.notify(title, body)

    def _dispatch(self, rule: Rule, event: Event, decision: Decision) -> None:
        values = {k: sanitize_text(v) for k, v in event.payload.items()}
        mode = decision.mode
        try:
            text = rule.say.format_map(_SafeFormat(values)) if rule.say else rule.id
        except Exception:  # noqa: BLE001 - a bad template must not abort the turn
            self._say("Error", f"rule '{rule.id}' has an invalid message template", rule)
            return
        if decision.reason == DOWNGRADED:
            text = f"{text} (would run '{rule.tool}', but it is not allowed to act unattended)"
        if mode == ACT:
            try:
                result = self.run_tool(rule.tool, rule.args)  # type: ignore[misc]
            except Exception as exc:  # noqa: BLE001 - a failing tool must not retry every tick
                # Fixed text only: the exception's message can contain paths or secrets.
                self._say("Error", f"{text} -> '{rule.tool}' failed ({type(exc).__name__})", rule)
            else:
                if getattr(result, "ok", True) is False:
                    self._say("Error", f"{text} -> '{rule.tool}' failed (tool reported an error)", rule)
                else:
                    self._say("Done", f"{text} -> ran {rule.tool}", rule)
        elif mode == ASK:
            with self._lock:
                self.pending_asks.append({"rule": rule.id, "text": text})
            self._say("Question", text, rule)
        else:
            self._say("Assistant", text, rule)


class ProactiveRunner:
    """Background thread publishing TimeTick events. Not used in tests."""

    def __init__(
        self,
        bus: EventBus,
        interval_s: float = 30.0,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.bus, self.interval_s, self.clock = bus, interval_s, clock
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def start(self) -> None:
        if self._t:
            return
        self._stop.clear()
        self._t = threading.Thread(target=self._loop, daemon=True, name="proactive")
        self._t.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.bus.publish(Event("TimeTick", {}, self.clock()))

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the loop to exit and join its thread (bounded by ``timeout``)."""
        self._stop.set()
        thread, self._t = self._t, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
