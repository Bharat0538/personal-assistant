"""Automatic fact extraction from conversation turns.

Two proposal sources, both feeding the existing Mem0-style `reconcile_facts`:
- `rules` (default when enabled): deterministic patterns for a few durable
  facts ("my name is", "I moved to", "I work at", "I'm allergic to"). No model.
- `llm`: asks a provider (ideally a small model) for a JSON list of facts.

Safety: proposals that look like secrets are never stored, and fact changes are
recorded so the CLI can show what was learned (`[facts] ...`).
"""

from __future__ import annotations

import json
import re
from typing import Any

from assistant.llm import LLMMessage, LLMProvider
from assistant.memory import Memory
from assistant.semantic import reconcile_facts

_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AIza[0-9A-Za-z_-]{20,}|password|passwd|secret|api[_-]?key|token)",
    re.IGNORECASE,
)

# (regex, fact key). Group 1 is the value. Case-sensitive on purpose so that
# captured values start with a capital letter (names, places, employers).
_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?i:my name is) ([A-Z][\w'-]*(?: [A-Z][\w'-]*)?)"), "name"),
    (
        re.compile(r"\bI (?:live|moved|relocated|am living) (?:in|to) ([A-Z][\w' -]{1,40}?)(?=[.,!?;]|$| and )"),
        "city",
    ),
    (re.compile(r"\bI work (?:at|for) ([A-Z][\w&' -]{1,40}?)(?=[.,!?;]|$| and )"), "employer"),
    (re.compile(r"\bI(?: am|'m) allergic to ([a-z][a-z ]{1,30}?)(?=[.,!?;]|$)"), "allergy"),
]


def looks_secret(text: str) -> bool:
    return bool(_SECRET_RE.search(text or ""))


def rule_extract(text: str) -> list[dict[str, str]]:
    """Return proposed {key, value} facts found by deterministic patterns."""
    found: list[dict[str, str]] = []
    for pattern, key in _RULES:
        for m in pattern.finditer(text or ""):
            value = m.group(1).strip()
            if value:
                found.append({"key": key, "value": value})
    return found


def _normalize_key(raw: str) -> str:
    return re.sub(r"\W+", "_", raw.strip().lower()).strip("_")[:40]


def llm_extract(provider: LLMProvider, user_message: str) -> list[dict[str, str]]:
    """Ask a provider for durable facts as a JSON list. Any failure -> []."""
    prompt = (
        "Extract durable facts about the user from their message. Reply with ONLY a JSON "
        'list of objects {"key": str, "value": str}, or []. Never include passwords, '
        "keys, tokens or other secrets."
    )
    try:
        resp = provider.chat(
            [LLMMessage(role="system", content=prompt), LLMMessage(role="user", content=user_message)],
            tools=None,
            temperature=0.0,
            max_tokens=256,
        )
        text = resp.content or ""
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end == -1:
            return []
        data = json.loads(text[start : end + 1])
    except Exception:  # noqa: BLE001 - extraction must never break a turn
        return []
    out: list[dict[str, str]] = []
    if not isinstance(data, list):
        return out
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("key"), str) and isinstance(item.get("value"), str):
            key = _normalize_key(item["key"])
            value = item["value"].strip()
            if key and value:
                out.append({"key": key, "value": value})
    return out


class FactExtractor:
    """Turns proposals into ADD/UPDATE/NOOP actions and applies them to memory."""

    def __init__(self, memory: Memory, mode: str = "rules", provider: LLMProvider | None = None) -> None:
        if mode not in {"rules", "llm"}:
            raise ValueError(f"unknown fact extraction mode: {mode}")
        if mode == "llm" and provider is None:
            raise ValueError("llm mode needs a provider")
        self.memory = memory
        self.mode = mode
        self.provider = provider
        self.last_changes: list[dict[str, Any]] = []
        self.last_skipped: int = 0

    def __call__(self, user_message: str) -> list[dict[str, Any]]:
        proposals = (
            rule_extract(user_message)
            if self.mode == "rules"
            else llm_extract(self.provider, user_message)  # type: ignore[arg-type]
        )
        existing = self.memory.get_all_facts()
        actions: list[dict[str, Any]] = []
        changes: list[dict[str, Any]] = []
        skipped = 0
        for p in proposals:
            key, value = p["key"], p["value"]
            if looks_secret(key) or looks_secret(value):
                skipped += 1
                continue
            if key not in existing:
                op, old = "ADD", None
            elif existing[key] == value:
                op, old = "NOOP", existing[key]
            else:
                op, old = "UPDATE", existing[key]
            actions.append({"op": op, "key": key, "value": value})
            if op != "NOOP":
                changes.append({"op": op, "key": key, "old": old, "new": value})
        reconcile_facts(self.memory, actions)
        self.last_changes = changes
        self.last_skipped = skipped
        return changes
