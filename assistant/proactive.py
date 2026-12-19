"""Proactive engine: events -> rules -> notify / ask / act, with anti-nag limits.

Design rules (see docs/IMPROVEMENT_PLAN.md, Phase 2):

* Off unless ``proactive.enabled`` is true.
* Default mode is ``notify``. ``ask`` notifies and waits for the user. ``act``
  runs a tool, but ONLY if the tool is on the rule-level ``act_tools`` allow-list
  in config AND the tool does not require confirmation; otherwise the rule is
  downgraded to ``notify``. Proactive code can therefore never bypass HITL.
* Every rule has quiet hours, a cooldown, and a per-day cap. Repeated
  dismissals suppress a rule for a while (anti-nag).
* Time is injected (``clock``) so everything is testable with a fake clock.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, time as dtime, timedelta
from typing import Any, Callable

NOTIFY, ASK, ACT = "notify", "ask", "act"
_MODES = {NOTIFY, ASK, ACT}
DISMISS_LIMIT = 3  # dismissals before a rule is suppressed
SUPPRESS_DAYS = 7


@dataclass
class Event:
    type: str  # e.g. "TimeTick", "ReminderDue", "CalendarChanged", "FileChanged"
    payload: dict[str, Any] = field(default_factory=dict)
    ts: datetime | None = None


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, list[Callable[[Event], None]]] = defaultdict(list)

    def subscribe(self, event_type: str, handler: Callable[[Event], None]) -> None:
        self._subs[event_type].append(handler)

    def publish(self, event: Event) -> None:
        for h in list(self._subs.get(event.type, [])) + list(self._subs.get("*", [])):
            try:
                h(event)
            except Exception:  # noqa: BLE001 - one bad handler must not stop others
                continue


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

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Rule":
        mode = str(d.get("mode", NOTIFY)).lower()
        if mode not in _MODES:
            raise ValueError(f"rule '{d.get('id')}': invalid mode '{mode}'")
        if not d.get("id") or not d.get("on"):
            raise ValueError("rule needs 'id' and 'on'")
        if d.get("at"):
            _parse_hhmm(str(d["at"]))
        return Rule(
            id=str(d["id"]),
            on=str(d["on"]),
            say=str(d.get("say", "")),
            mode=mode,
            at=str(d.get("at", "")),
            match=dict(d.get("match") or {}),
            tool=str(d.get("tool", "")),
            args=dict(d.get("args") or {}),
            quiet_hours=str(d.get("quiet_hours", "")),
            cooldown_s=int(d.get("cooldown_s", 0)),
            max_per_day=int(d.get("max_per_day", 5)),
        )


def _parse_hhmm(s: str) -> dtime:
    h, m = s.strip().split(":")
    return dtime(int(h), int(m))


def in_quiet_hours(spec: str, now: datetime) -> bool:
    if not spec:
        return False
    a, b = spec.split("-")
    start, end = _parse_hhmm(a), _parse_hhmm(b)
    t = now.time()
    if start <= end:
        return start <= t < end
    return t >= start or t < end  # wraps midnight


class _SafeFormat(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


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
    ) -> None:
        self.rules = {r.id: r for r in rules}
        self.notify = notify
        self.clock = clock
        self.run_tool = run_tool
        self.act_tools = set(act_tools or ())
        self._needs_confirm = tool_requires_confirmation or (lambda _n: True)
        self._last_fired: dict[str, datetime] = {}
        self._fired_today: dict[str, tuple[str, int]] = {}  # rule -> (date, count)
        self._dismissals: dict[str, int] = defaultdict(int)
        self._suppressed_until: dict[str, datetime] = {}
        self._at_done: dict[str, str] = {}  # rule -> date already fired for `at`
        self.pending_asks: list[dict[str, str]] = []

    def attach(self, bus: EventBus) -> None:
        bus.subscribe("*", self.handle)

    # -- anti-nag ---------------------------------------------------------- #
    def dismiss(self, rule_id: str) -> None:
        self._dismissals[rule_id] += 1
        if self._dismissals[rule_id] >= DISMISS_LIMIT:
            self._suppressed_until[rule_id] = self.clock() + timedelta(days=SUPPRESS_DAYS)
            self._dismissals[rule_id] = 0

    def _allowed(self, rule: Rule, now: datetime) -> bool:
        if self._suppressed_until.get(rule.id, now) > now:
            return False
        if in_quiet_hours(rule.quiet_hours, now):
            return False
        last = self._last_fired.get(rule.id)
        if last and (now - last).total_seconds() < rule.cooldown_s:
            return False
        day, count = self._fired_today.get(rule.id, ("", 0))
        if day == now.date().isoformat() and count >= rule.max_per_day:
            return False
        return True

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

    # -- main entry ---------------------------------------------------------- #
    def handle(self, event: Event) -> list[str]:
        """Process one event; returns ids of rules that fired."""
        now = event.ts or self.clock()
        fired: list[str] = []
        for rule in self.rules.values():
            if not self._matches(rule, event, now) or not self._allowed(rule, now):
                continue
            self._fire(rule, event, now)
            fired.append(rule.id)
        return fired

    def _fire(self, rule: Rule, event: Event, now: datetime) -> None:
        text = rule.say.format_map(_SafeFormat(event.payload)) if rule.say else rule.id
        mode = rule.mode
        if mode == ACT:
            ok = (
                self.run_tool is not None
                and rule.tool in self.act_tools
                and not self._needs_confirm(rule.tool)
            )
            if not ok:
                mode = NOTIFY  # downgrade: never act outside the allow-list / HITL gate
                text = f"{text} (would run '{rule.tool}', but it is not allowed to act unattended)"
        try:
            if mode == ACT:
                try:
                    self.run_tool(rule.tool, rule.args)  # type: ignore[misc]
                except Exception as exc:  # noqa: BLE001 - a failing tool must not retry every tick
                    self.notify("Error", f"{text} -> '{rule.tool}' failed: {exc}")
                else:
                    self.notify("Done", f"{text} -> ran {rule.tool}")
            elif mode == ASK:
                self.pending_asks.append({"rule": rule.id, "text": text})
                self.notify("Question", text)
            else:
                self.notify("Assistant", text)
        finally:
            # Always count the firing, even if dispatch raised, so anti-nag limits hold.
            self._last_fired[rule.id] = now
            day, count = self._fired_today.get(rule.id, ("", 0))
            today = now.date().isoformat()
            self._fired_today[rule.id] = (today, count + 1 if day == today else 1)
            if rule.at:
                self._at_done[rule.id] = today


class ProactiveRunner:
    """Background thread publishing TimeTick events. Not used in tests."""

    def __init__(self, bus: EventBus, interval_s: float = 30.0) -> None:
        self.bus, self.interval_s = bus, interval_s
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def start(self) -> None:
        if self._t:
            return
        self._t = threading.Thread(target=self._loop, daemon=True, name="proactive")
        self._t.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.bus.publish(Event("TimeTick", {}, datetime.now()))

    def stop(self) -> None:
        self._stop.set()
