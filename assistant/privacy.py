"""Privacy layer: redaction, egress policy and an egress ledger.

Everything that leaves the machine for a cloud LLM passes through
``PrivacyGuardedProvider``:

1. **Egress policy** - in ``local_only`` mode only local providers (mock, ollama
   on a loopback address) may be used; anything else is refused *before* any
   data is sent.
2. **Redaction** - an outbound *copy* of the messages is scrubbed of secrets
   (API keys, tokens, private key blocks, ``KEY=value`` secret assignments and,
   optionally, emails/phone numbers). Stored conversation history is untouched.
3. **Ledger** - one ``egress_log`` row per request: provider, model, byte count
   and how many redactions were made. Never the content itself.

The redactor is deliberately conservative and pattern based: it reduces
accidental leakage, it is not a guarantee. Use ``local_only`` when data must
not leave the machine.
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Iterator

from assistant.llm import LLMMessage, LLMProvider, LLMResponse, StreamEvent

REDACTED = "[REDACTED]"

# (label, pattern). Order matters: specific key formats before generic ones.
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
            re.DOTALL,
        ),
    ),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{8,}")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{16,}")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b")),
    (
        "bearer_token",
        re.compile(r"(?i)\b(authorization:\s*bearer|bearer)\s+[A-Za-z0-9._\-]{16,}"),
    ),
]

# NAME=value / NAME: value where NAME looks secret. Keeps the name, drops the value.
_ASSIGNMENT = re.compile(
    r"(?im)\b([A-Z0-9_\-]*(?:API[_\-]?KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE[_\-]?KEY)"
    r"[A-Z0-9_\-]*)\s*([=:])\s*(?!\[REDACTED\])(\"[^\"\n]+\"|'[^'\n]+'|[^\s\"',;]+)"
)

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s\-.]?)?(?:\(?\d{3,5}\)?[\s\-.]?)\d{3,4}[\s\-.]?\d{3,4}(?!\w)")


def redact_text(text: str, *, pii: bool = False) -> tuple[str, int]:
    """Return ``(clean_text, number_of_redactions)``."""
    if not text:
        return text, 0
    count = 0

    def _sub(pattern: re.Pattern[str], repl: Any, s: str) -> str:
        nonlocal count
        s, n = pattern.subn(repl, s)
        count += n
        return s

    for _label, pat in _SECRET_PATTERNS:
        text = _sub(pat, REDACTED, text)
    text = _sub(_ASSIGNMENT, lambda m: f"{m.group(1)}{m.group(2)} {REDACTED}", text)
    if pii:
        text = _sub(_EMAIL, "[EMAIL]", text)
        # Only treat long digit runs as phones to limit false positives.
        text = _sub(
            _PHONE,
            lambda m: "[PHONE]" if len(re.sub(r"\D", "", m.group(0))) >= 9 else m.group(0),
            text,
        )
    return text, count


def redact_messages(
    messages: list[LLMMessage], *, pii: bool = False
) -> tuple[list[LLMMessage], int]:
    """Return redacted *copies* of messages (inputs are not mutated)."""
    out: list[LLMMessage] = []
    total = 0
    for m in messages:
        new = replace(m)
        if m.content:
            new.content, n = redact_text(m.content, pii=pii)
            total += n
        if m.tool_calls:
            calls = []
            for tc in m.tool_calls:
                tc2 = {**tc, "function": dict(tc.get("function", {}))}
                args = tc2["function"].get("arguments")
                if isinstance(args, str) and args:
                    tc2["function"]["arguments"], n = redact_text(args, pii=pii)
                    total += n
                calls.append(tc2)
            new.tool_calls = calls
        out.append(new)
    return out, total


# --------------------------------------------------------------------------- #
# Egress policy
# --------------------------------------------------------------------------- #
LOCAL_PROVIDERS = {"mock", "ollama"}
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


class EgressBlocked(RuntimeError):
    """Raised when policy forbids sending data to a provider."""


def is_loopback_url(url: str) -> bool:
    host = urllib.parse.urlparse(url if "://" in url else f"//{url}").hostname or ""
    return host.lower() in _LOOPBACK_HOSTS


@dataclass
class EgressPolicy:
    mode: str = "cloud"  # "cloud" | "local_only"
    allowed_providers: tuple[str, ...] = ()  # extra providers allowed in cloud mode; empty = all

    def check(self, provider: str, base_url: str = "") -> None:
        name = (provider or "").lower()
        if self.mode == "local_only":
            if name not in LOCAL_PROVIDERS:
                raise EgressBlocked(
                    f"Provider '{name}' is blocked: privacy.mode is 'local_only'."
                )
            if name == "ollama" and base_url and not is_loopback_url(base_url):
                raise EgressBlocked(
                    "Ollama base_url must be a loopback address in local_only mode."
                )
            return
        if self.allowed_providers and name not in self.allowed_providers and name not in LOCAL_PROVIDERS:
            raise EgressBlocked(f"Provider '{name}' is not in privacy.allowed_providers.")


# --------------------------------------------------------------------------- #
# Ledger
# --------------------------------------------------------------------------- #
class PrivacyLedger:
    """Metadata-only record of outbound LLM requests (shares Memory's DB)."""

    def __init__(self, memory: Any) -> None:
        self._memory = memory
        with memory._lock:
            memory._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS egress_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    bytes_sent INTEGER NOT NULL DEFAULT 0,
                    redactions INTEGER NOT NULL DEFAULT 0,
                    blocked INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            memory._conn.commit()

    def record(
        self, provider: str, model: str, bytes_sent: int, redactions: int, blocked: bool = False
    ) -> None:
        m = self._memory
        with m._lock:
            m._conn.execute(
                "INSERT INTO egress_log (provider, model, bytes_sent, redactions, blocked, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    provider,
                    model,
                    int(bytes_sent),
                    int(redactions),
                    1 if blocked else 0,
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ),
            )
            m._conn.commit()

    def summary(self, since_iso: str | None = None) -> list[dict[str, Any]]:
        """Per-provider totals, optionally since an ISO timestamp (default: today UTC)."""
        if since_iso is None:
            since_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00")
        m = self._memory
        with m._lock:
            rows = m._conn.execute(
                """
                SELECT provider, model, COUNT(*) AS requests,
                       SUM(bytes_sent) AS bytes_sent, SUM(redactions) AS redactions,
                       SUM(blocked) AS blocked
                FROM egress_log WHERE created_at >= ?
                GROUP BY provider, model ORDER BY provider, model
                """,
                (since_iso,),
            ).fetchall()
        return [dict(r) for r in rows]


# --------------------------------------------------------------------------- #
# Provider wrapper
# --------------------------------------------------------------------------- #
class PrivacyGuardedProvider(LLMProvider):
    """Wraps any provider: policy check -> redact copy -> ledger -> delegate."""

    def __init__(
        self,
        inner: LLMProvider,
        provider_name: str,
        policy: EgressPolicy,
        ledger: PrivacyLedger | None = None,
        *,
        redact: bool = True,
        redact_pii: bool = False,
        base_url: str = "",
    ) -> None:
        super().__init__(inner.model, inner.api_key)
        self.inner = inner
        self.provider_name = provider_name.lower()
        self.policy = policy
        self.ledger = ledger
        self.redact = redact
        self.redact_pii = redact_pii
        self.base_url = base_url
        self.policy.check(self.provider_name, base_url)  # fail fast at construction
        # ollama counts as local only when it points at loopback; otherwise its traffic
        # leaves the machine and gets the same redaction and ledger treatment as cloud.
        self.is_local = self.provider_name == "mock" or (
            self.provider_name == "ollama" and is_loopback_url(base_url)
        )

    def supports_tools(self) -> bool:
        return self.inner.supports_tools()

    def _prepare(self, messages: list[LLMMessage]) -> list[LLMMessage]:
        try:
            self.policy.check(self.provider_name, self.base_url)
        except EgressBlocked:
            if self.ledger:
                self.ledger.record(self.provider_name, self.model, 0, 0, blocked=True)
            raise
        redactions = 0
        if self.redact and not self.is_local:
            messages, redactions = redact_messages(messages, pii=self.redact_pii)
        if self.ledger and not self.is_local:
            size = sum(len((m.content or "").encode("utf-8")) for m in messages)
            self.ledger.record(self.provider_name, self.model, size, redactions)
        return messages

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=1024, stream=False) -> LLMResponse:
        return self.inner.chat(
            self._prepare(messages),
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
        )

    def chat_stream(self, messages, tools=None, temperature=0.7, max_tokens=1024) -> Iterator[StreamEvent]:
        return self.inner.chat_stream(
            self._prepare(messages),
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
        )
