"""Typed event catalogue for the proactive engine (docs/CODEBASE_REVIEW.md, section 1).

``Event.type`` stays a string so existing rules keep working. This module is the
registry of what may be published: each ``EventSpec`` declares the payload fields
an event may carry. Payloads hold labels and IDs, never content such as titles,
subjects, bodies or paths.

Only the event types that have a source in the code today are declared here.
New sources add their entry when they land.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass


class UnknownEventError(ValueError):
    """The event type is not in the catalogue."""


class UndeclaredPayloadError(ValueError):
    """The payload carries a field the catalogue does not declare for this type."""


@dataclass(frozen=True)
class EventSpec:
    name: str
    fields: frozenset[str]
    source: str
    privacy: str  # none | personal | sensitive


FEEDBACK_ACTIONS = frozenset({"acted", "dismissed", "snoozed", "ignored"})

CATALOGUE: dict[str, EventSpec] = {
    "TimeTick": EventSpec("TimeTick", frozenset(), "ProactiveRunner", "none"),
    "ReminderDue": EventSpec(
        "ReminderDue",
        frozenset({"id", "title", "due_at"}),  # the message body is never copied
        "ReminderScheduler.on_fire (ReminderBridge)",
        "personal",
    ),
    "UserFeedback": EventSpec(
        "UserFeedback",
        frozenset({"rule_id", "action"}),
        "CLI /triggers",
        "none",
    ),
}


def spec_for(event_type: str) -> EventSpec:
    spec = CATALOGUE.get(event_type)
    if spec is None:
        raise UnknownEventError(f"unknown event type '{event_type}'")
    return spec


def validate_event(event_type: str, payload: Mapping[str, object]) -> None:
    """Raise if the type is unknown, a payload field is undeclared, or a feedback action is invalid."""
    spec = spec_for(event_type)
    extra = sorted(set(payload) - spec.fields)
    if extra:
        raise UndeclaredPayloadError(
            f"event '{event_type}' does not declare field(s) {', '.join(extra)}"
        )
    if event_type == "UserFeedback" and payload.get("action") not in FEEDBACK_ACTIONS:
        raise ValueError("UserFeedback.action must be acted, dismissed, snoozed or ignored")


def sanitize_text(value: object, limit: int = 80) -> str:
    """Make event-supplied text safe to show: no control characters or newlines, at most ``limit`` chars."""
    text = str(value)
    cleaned = "".join(
        " " if unicodedata.category(ch).startswith("C") else ch for ch in text
    )
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > limit:
        cleaned = cleaned[: max(0, limit - 3)] + "..."
    return cleaned
