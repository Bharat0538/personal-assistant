"""Small decider: is this message small talk (no tools needed) or a tool request?

Interface mirrors Freefall's `decide/base.py`: a bounded question, answered by
the cheapest backend that can answer it. Failure is always fail-safe: if a
decider raises, the orchestrator keeps tools available.

- RuleDecider: deterministic, zero-cost (default when enabled).
- ModelDecider: asks a small provider for one word; anything other than "chat"
  is treated as "tool".
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from assistant.llm import LLMMessage, LLMProvider

_SMALL_TALK_RE = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|good (morning|night|evening)|how are you\??|bye|goodbye|ok|okay|cool|nice)[\s!.?]*$",
    re.I,
)


@dataclass(frozen=True)
class Decision:
    route: str  # "chat" (no tools needed) | "tool"
    reason: str = ""


class Decider(ABC):
    @abstractmethod
    def decide(self, text: str) -> Decision:
        raise NotImplementedError


class RuleDecider(Decider):
    def decide(self, text: str) -> Decision:
        if _SMALL_TALK_RE.match(text or ""):
            return Decision("chat", "small talk")
        return Decision("tool", "default: tools available")


class ModelDecider(Decider):
    _SYSTEM = (
        "Decide whether the user's message needs a tool (search, files, calculator, "
        "reminders, device control) or is just conversation. Reply with exactly one word: "
        "chat or tool."
    )

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def decide(self, text: str) -> Decision:
        resp = self.provider.chat(
            [LLMMessage(role="system", content=self._SYSTEM), LLMMessage(role="user", content=text)],
            tools=None,
            temperature=0.0,
            max_tokens=4,
        )
        word = (resp.content or "").strip().lower()
        return Decision("chat" if word.startswith("chat") else "tool", f"model said {word!r}")
