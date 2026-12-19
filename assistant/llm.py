"""LLM provider abstraction for the personal assistant.

Defines a common interface for chat completion and streaming across multiple
providers (Mock, OpenAI, Anthropic, Google Gemini, and local Ollama), plus
four-bucket token accounting and estimated cost calculation.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterator


# Pricing per 1M tokens (USD): (uncached_input, cache_write, cache_read, output)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float, float]] = {
    # OpenAI (late 2026 + legacy)
    "gpt-6-luna": (0.10, 0.10, 0.01, 0.50),
    "gpt-6.1-terra": (1.00, 1.00, 0.05, 5.00),
    "gpt-6.2-sol": (2.00, 2.00, 0.10, 10.00),
    "gpt-6.3-astra": (8.00, 8.00, 0.40, 40.00),
    "gpt-4o-mini": (0.15, 0.15, 0.075, 0.60),
    "gpt-4o": (2.50, 2.50, 1.25, 10.00),
    # Anthropic (late 2026 + legacy)
    "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50),
    "claude-sonnet-5-5": (2.00, 2.50, 0.10, 10.00),
    "claude-opus-5-5": (4.00, 5.00, 0.20, 20.00),
    "claude-3-5-haiku-20241022": (0.80, 1.00, 0.08, 4.00),
    # Google Gemini (late 2026)
    "gemini-3.5-flash-lite": (0.30, 0.30, 0.075, 2.50),
    "gemini-4-hydrogen": (1.50, 1.50, 0.375, 7.50),
    "gemini-4-neon": (3.00, 3.00, 0.75, 15.00),
    "gemini-4-carbon": (4.00, 4.00, 1.00, 20.00),
    # Local / offline
    "mock-model": (0.0, 0.0, 0.0, 0.0),
}


@dataclass
class TokenUsage:
    """Four-bucket token accounting compatible with modern prompt caching."""

    uncached_input: int = 0
    cache_write: int = 0
    cache_read: int = 0
    output: int = 0

    @property
    def total_input(self) -> int:
        return self.uncached_input + self.cache_write + self.cache_read

    @property
    def total_tokens(self) -> int:
        return self.total_input + self.output

    def estimated_cost_usd(self, model: str) -> float:
        return estimate_cost_usd(model, self)


def estimate_cost_usd(model: str, usage: TokenUsage) -> float:
    """Estimate USD cost for a turn from model pricing table."""
    key = model.lower().strip()
    rates = MODEL_PRICING_PER_1M.get(key)
    if rates is None:
        # Match prefix for dated snapshots (e.g. gpt-6-luna-2026-10-01)
        for known, r in MODEL_PRICING_PER_1M.items():
            if key.startswith(known):
                rates = r
                break
    if rates is None:
        return 0.0
    in_r, cw_r, cr_r, out_r = rates
    return (
        (usage.uncached_input * in_r)
        + (usage.cache_write * cw_r)
        + (usage.cache_read * cr_r)
        + (usage.output * out_r)
    ) / 1_000_000.0


@dataclass
class LLMMessage:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    name: str | None = None
    tool_call_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            d["content"] = self.content
        if self.tool_calls is not None:
            d["tool_calls"] = self.tool_calls
        if self.name is not None:
            d["name"] = self.name
        if self.tool_call_id is not None:
            d["tool_call_id"] = self.tool_call_id
        return d


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] | None = None
    provider: str = ""
    model: str = ""
    usage: TokenUsage | None = None


@dataclass
class StreamEvent:
    """Event emitted during streamed chat completions."""

    type: str  # "text_delta" | "done"
    text: str = ""
    response: LLMResponse | None = None


class LLMProvider(ABC):
    """Abstract base class for LLM chat providers."""

    def __init__(self, model: str, api_key: str | None = None, **kwargs: Any):
        self.model = model
        self.api_key = api_key
        self.kwargs = kwargs

    @abstractmethod
    def chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
    ) -> LLMResponse:
        """Send a chat completion request and return the response."""
        raise NotImplementedError

    def chat_stream(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Iterator[StreamEvent]:
        """Stream a chat completion, yielding text_delta events and a final done event."""
        resp = self.chat(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        if resp.content and not resp.tool_calls:
            yield StreamEvent(type="text_delta", text=resp.content)
        yield StreamEvent(type="done", response=resp)

    def supports_tools(self) -> bool:
        return False


class MockProvider(LLMProvider):
    """Mock LLM provider for offline testing and demos.

    Echoes the user's last message and demonstrates tool-call decisions
    based on simple keyword matching so the full flow can be tested
    without any API key.
    """

    def __init__(self, model: str = "mock-model", **kwargs: Any):
        super().__init__(model=model, **kwargs)

    def supports_tools(self) -> bool:
        return True

    @staticmethod
    def _estimate_usage(messages: list[LLMMessage], output_text: str) -> TokenUsage:
        in_chars = sum(len(m.content or "") for m in messages)
        return TokenUsage(
            uncached_input=max(1, in_chars // 4),
            output=max(1, len(output_text) // 4),
        )

    def chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
    ) -> LLMResponse:
        # Find the last user message and any trailing tool results
        user_text = ""
        last_tool_results: list[dict[str, Any]] = []
        for msg in reversed(messages):
            if msg.role == "tool" and msg.content and not user_text:
                try:
                    last_tool_results.append(json.loads(msg.content))
                except (json.JSONDecodeError, TypeError):
                    last_tool_results.append({"raw": msg.content})
            elif msg.role == "user":
                user_text = msg.content or ""
                break

        # If we just received tool results, synthesize a final answer from them
        if last_tool_results:
            parts = []
            for res in last_tool_results:
                if not isinstance(res, dict):
                    continue
                if res.get("ok"):
                    if res.get("output"):
                        parts.append(res["output"])
                    elif res.get("data") is not None:
                        parts.append(str(res["data"]))
                else:
                    parts.append(f"Tool error: {res.get('error')}")
            content = "\n".join(parts) if parts else "I couldn't get a useful result."
            return LLMResponse(
                content=content,
                provider="mock",
                model=self.model,
                usage=self._estimate_usage(messages, content),
            )

        lower = user_text.lower()
        available = {
            t.get("function", {}).get("name")
            for t in (tools or [])
            if isinstance(t, dict)
        }

        def _call(name: str, args: dict[str, Any]) -> LLMResponse:
            content = f"Let me use the {name} tool."
            return LLMResponse(
                content=content,
                tool_calls=[{
                    "id": f"call_mock_{name}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }],
                provider="mock",
                model=self.model,
                usage=self._estimate_usage(messages, content),
            )

        # Time/date -> plugin tool time_now (when available)
        if any(w in lower for w in ("what time", "current time", "what date", "current date", "today's date", "what day")):
            if "time_now" in available:
                return _call("time_now", {})
            content = "I don't have a time tool available in this mock setup."
            return LLMResponse(
                content=content,
                provider="mock",
                model=self.model,
                usage=self._estimate_usage(messages, content),
            )

        # When `tools` is explicitly provided (e.g. from Orchestrator), only
        # call tools that are actually registered; when `tools is None`, allow
        # built-in demo tools for standalone unit tests.
        def _is_enabled(tool_name: str) -> bool:
            return tools is None or tool_name in available

        has_math_word = any(w in lower for w in ("calculate", "compute", "math", "what is", "how much"))
        has_math_expr = bool(re.search(r"\d\s*[\+\-\*/]\s*\d", user_text))
        if (has_math_word or has_math_expr) and not any(w in lower for w in ("list", "files")):
            expr = self._extract_expression(user_text)
            if expr and _is_enabled("calculator"):
                return _call("calculator", {"expression": expr})

        if any(w in lower for w in ("list", "files", "directory", "pwd", "what files")):
            if _is_enabled("run_command"):
                return _call("run_command", {"command": "ls"})
            if _is_enabled("filesystem"):
                return _call("filesystem", {"action": "list"})

        if any(w in lower for w in ("search", "look up", "find online", "web")):
            if _is_enabled("web_search"):
                return _call("web_search", {"query": user_text})

        content = (
            f"I received your message: '{user_text}'. "
            "I'm running in mock mode (no LLM API key configured). "
            "Try asking me to calculate something, list files, search the web, "
            "or ask for the current time."
        )
        return LLMResponse(
            content=content,
            provider="mock",
            model=self.model,
            usage=self._estimate_usage(messages, content),
        )

    def chat_stream(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Iterator[StreamEvent]:
        resp = self.chat(
            messages, tools=tools, temperature=temperature, max_tokens=max_tokens
        )
        if resp.content and not resp.tool_calls:
            # Emit word-by-word chunks to exercise streaming consumers offline
            tokens = re.findall(r"\S+\s*", resp.content)
            for tok in tokens:
                yield StreamEvent(type="text_delta", text=tok)
        yield StreamEvent(type="done", response=resp)

    @staticmethod
    def _extract_expression(text: str) -> str | None:
        m = re.search(r"[\d\s\+\-\*/\.\(\)]*\d[\d\s\+\-\*/\.\(\)]*", text)
        if m:
            return m.group(0).strip() or None
        return None


class OpenAIProvider(LLMProvider):
    """OpenAI chat completion provider (with streaming & usage accounting)."""

    provider_name = "openai"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ):
        super().__init__(model=model, api_key=api_key, **kwargs)
        self.base_url = base_url
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - depends on install
            raise ImportError(
                "The 'openai' package is required to use OpenAIProvider. "
                "Install it with: pip install openai"
            ) from exc
        client_kwargs: dict[str, Any] = {
            "api_key": api_key or os.environ.get("OPENAI_API_KEY")
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = OpenAI(**client_kwargs)

    def supports_tools(self) -> bool:
        return True

    @staticmethod
    def _extract_usage(usage_obj: Any) -> TokenUsage | None:
        if usage_obj is None:
            return None
        prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        details = getattr(usage_obj, "prompt_tokens_details", None)
        cached_tokens = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
        return TokenUsage(
            uncached_input=max(0, prompt_tokens - cached_tokens),
            cache_read=cached_tokens,
            output=completion_tokens,
        )

    def chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
    ) -> LLMResponse:
        if stream:
            final_resp: LLMResponse | None = None
            for ev in self.chat_stream(
                messages, tools=tools, temperature=temperature, max_tokens=max_tokens
            ):
                if ev.type == "done" and ev.response is not None:
                    final_resp = ev.response
            if final_resp is not None:
                return final_resp

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        msg = choice.message

        tool_calls: list[dict[str, Any]] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append({
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                })

        return LLMResponse(
            content=msg.content or "",
            tool_calls=tool_calls,
            raw=response.model_dump() if hasattr(response, "model_dump") else None,
            provider=self.provider_name,
            model=self.model,
            usage=self._extract_usage(getattr(response, "usage", None)),
        )

    def chat_stream(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Iterator[StreamEvent]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        stream_iter = self._client.chat.completions.create(**kwargs)
        content_parts: list[str] = []
        tc_acc: dict[int, dict[str, Any]] = {}
        usage: TokenUsage | None = None

        for chunk in stream_iter:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage = self._extract_usage(chunk_usage)
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue

            delta_text = getattr(delta, "content", None)
            if delta_text:
                content_parts.append(delta_text)
                yield StreamEvent(type="text_delta", text=delta_text)

            delta_tcs = getattr(delta, "tool_calls", None) or []
            for dtc in delta_tcs:
                idx = int(getattr(dtc, "index", 0) or 0)
                entry = tc_acc.setdefault(
                    idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if getattr(dtc, "id", None):
                    entry["id"] = dtc.id
                if getattr(dtc, "type", None):
                    entry["type"] = dtc.type
                fn = getattr(dtc, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        entry["function"]["name"] += fn.name
                    if getattr(fn, "arguments", None):
                        entry["function"]["arguments"] += fn.arguments

        tool_calls = [tc_acc[i] for i in sorted(tc_acc.keys())]
        resp = LLMResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            provider=self.provider_name,
            model=self.model,
            usage=usage,
        )
        yield StreamEvent(type="done", response=resp)


class OllamaProvider(OpenAIProvider):
    """Local Ollama provider via its OpenAI-compatible Chat Completions API."""

    provider_name = "ollama"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ):
        resolved_url = (
            base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or "http://localhost:11434/v1"
        )
        super().__init__(
            model=model,
            api_key=api_key or "ollama",
            base_url=resolved_url,
            **kwargs,
        )


class AnthropicProvider(LLMProvider):
    """Anthropic chat completion provider (with streaming & cache-aware usage)."""

    def __init__(self, model: str, api_key: str | None = None, **kwargs: Any):
        super().__init__(model=model, api_key=api_key, **kwargs)
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on install
            raise ImportError(
                "The 'anthropic' package is required to use AnthropicProvider. "
                "Install it with: pip install anthropic"
            ) from exc
        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )

    def supports_tools(self) -> bool:
        return True

    @staticmethod
    def _extract_usage(usage_obj: Any) -> TokenUsage | None:
        if usage_obj is None:
            return None
        return TokenUsage(
            uncached_input=int(getattr(usage_obj, "input_tokens", 0) or 0),
            cache_write=int(getattr(usage_obj, "cache_creation_input_tokens", 0) or 0),
            cache_read=int(getattr(usage_obj, "cache_read_input_tokens", 0) or 0),
            output=int(getattr(usage_obj, "output_tokens", 0) or 0),
        )

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert OpenAI-style tool definitions to Anthropic tools."""
        converted = []
        for t in tools:
            fn = t.get("function", t)
            converted.append({
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "input_schema": fn.get(
                    "parameters", {"type": "object", "properties": {}}
                ),
            })
        return converted

    @staticmethod
    def _convert_messages(
        messages: list[LLMMessage],
    ) -> tuple[str, list[dict[str, Any]]]:
        """Convert internal messages into Anthropic's message format."""
        system_parts: list[str] = []
        sections: list[dict[str, Any]] = []
        pending_tool_results: list[dict[str, Any]] = []

        def flush_tool_results() -> None:
            if pending_tool_results:
                sections.append({"role": "user", "content": list(pending_tool_results)})
                pending_tool_results.clear()

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                continue
            if msg.role == "tool":
                pending_tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or msg.name or "",
                    "content": msg.content or "",
                })
                continue
            flush_tool_results()
            if msg.role == "assistant":
                if msg.tool_calls:
                    blocks: list[dict[str, Any]] = []
                    if msg.content:
                        blocks.append({"type": "text", "text": msg.content})
                    for tc in msg.tool_calls:
                        fn = tc.get("function", {})
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                        except (json.JSONDecodeError, TypeError):
                            args = {}
                        blocks.append({
                            "type": "tool_use",
                            "id": tc.get("id", ""),
                            "name": fn.get("name", ""),
                            "input": args if isinstance(args, dict) else {},
                        })
                    sections.append({"role": "assistant", "content": blocks})
                else:
                    sections.append({"role": "assistant", "content": msg.content or ""})
            else:
                sections.append({"role": "user", "content": msg.content or ""})
        flush_tool_results()

        # Merge consecutive same-role sections (Anthropic requires alternating roles)
        merged: list[dict[str, Any]] = []
        for sec in sections:
            if merged and merged[-1]["role"] == sec["role"]:
                prev = merged[-1]
                prev_c, cur_c = prev["content"], sec["content"]
                if isinstance(prev_c, str) and isinstance(cur_c, str):
                    prev["content"] = prev_c + "\n" + cur_c
                elif isinstance(prev_c, list) and isinstance(cur_c, list):
                    prev["content"] = prev_c + cur_c
                elif isinstance(prev_c, str):
                    prev["content"] = [{"type": "text", "text": prev_c}] + cur_c
                else:
                    prev["content"] = prev_c + [{"type": "text", "text": cur_c}]
            else:
                merged.append(sec)

        return "\n\n".join(system_parts), merged

    def _parse_response(self, response: Any) -> LLMResponse:
        content = ""
        tool_calls: list[dict[str, Any]] = []
        for block in getattr(response, "content", []) or []:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": json.dumps(block.input),
                    },
                })
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            provider="anthropic",
            model=self.model,
            usage=self._extract_usage(getattr(response, "usage", None)),
        )

    def _build_kwargs(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        system, chat_messages = self._convert_messages(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": chat_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = self._convert_tools(tools)
        return kwargs

    def chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
    ) -> LLMResponse:
        if stream and hasattr(self._client.messages, "stream"):
            final_resp: LLMResponse | None = None
            for ev in self.chat_stream(
                messages, tools=tools, temperature=temperature, max_tokens=max_tokens
            ):
                if ev.type == "done" and ev.response is not None:
                    final_resp = ev.response
            if final_resp is not None:
                return final_resp

        kwargs = self._build_kwargs(messages, tools, temperature, max_tokens)
        response = self._client.messages.create(**kwargs)
        return self._parse_response(response)

    def chat_stream(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Iterator[StreamEvent]:
        if not hasattr(self._client.messages, "stream"):
            yield from super().chat_stream(
                messages, tools=tools, temperature=temperature, max_tokens=max_tokens
            )
            return

        kwargs = self._build_kwargs(messages, tools, temperature, max_tokens)
        with self._client.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                if text:
                    yield StreamEvent(type="text_delta", text=text)
            final_msg = stream.get_final_message()
        yield StreamEvent(type="done", response=self._parse_response(final_msg))


class GeminiProvider(LLMProvider):
    """Google Gemini provider via the official `google-genai` SDK."""

    def __init__(self, model: str, api_key: str | None = None, **kwargs: Any):
        super().__init__(model=model, api_key=api_key, **kwargs)
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ImportError(
                "The 'google-genai' package is required to use GeminiProvider. "
                "Install it with: pip install google-genai"
            ) from exc
        resolved_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        self._client = genai.Client(api_key=resolved_key)

    def supports_tools(self) -> bool:
        return True

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        declarations = []
        for t in tools:
            fn = t.get("function", t)
            declarations.append({
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get(
                    "parameters", {"type": "object", "properties": {}}
                ),
            })
        return [{"function_declarations": declarations}] if declarations else []

    @staticmethod
    def _convert_messages(
        messages: list[LLMMessage],
    ) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                continue
            if msg.role == "tool":
                try:
                    resp_obj = json.loads(msg.content or "{}")
                    if not isinstance(resp_obj, dict):
                        resp_obj = {"result": resp_obj}
                except (json.JSONDecodeError, TypeError):
                    resp_obj = {"result": msg.content or ""}
                contents.append({
                    "role": "user",
                    "parts": [{
                        "function_response": {
                            "name": msg.name or "tool",
                            "response": resp_obj,
                        }
                    }],
                })
                continue
            if msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls or []:
                    fn = tc.get("function", {})
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    parts.append({
                        "function_call": {
                            "name": fn.get("name", ""),
                            "args": args if isinstance(args, dict) else {},
                        }
                    })
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            else:
                contents.append({
                    "role": "user",
                    "parts": [{"text": msg.content or ""}],
                })
        return "\n\n".join(system_parts), contents

    @staticmethod
    def _extract_usage(usage_meta: Any) -> TokenUsage | None:
        if usage_meta is None:
            return None
        prompt_tokens = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
        cached_tokens = int(getattr(usage_meta, "cached_content_token_count", 0) or 0)
        output_tokens = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
        return TokenUsage(
            uncached_input=max(0, prompt_tokens - cached_tokens),
            cache_read=cached_tokens,
            output=output_tokens,
        )

    def _parse_response(self, response: Any) -> LLMResponse:
        content = getattr(response, "text", None) or ""
        tool_calls: list[dict[str, Any]] = []
        fn_calls = getattr(response, "function_calls", None) or []
        for idx, fc in enumerate(fn_calls):
            tool_calls.append({
                "id": getattr(fc, "id", None) or f"call_gemini_{idx}",
                "type": "function",
                "function": {
                    "name": getattr(fc, "name", ""),
                    "arguments": json.dumps(getattr(fc, "args", {}) or {}),
                },
            })
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            provider="gemini",
            model=self.model,
            usage=self._extract_usage(getattr(response, "usage_metadata", None)),
        )

    def chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
    ) -> LLMResponse:
        system, contents = self._convert_messages(messages)
        config: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system:
            config["system_instruction"] = system
        if tools:
            config["tools"] = self._convert_tools(tools)

        response = self._client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        return self._parse_response(response)


def create_provider(
    provider: str,
    model: str,
    api_key: str | None = None,
    **kwargs: Any,
) -> LLMProvider:
    """Factory function to create an LLM provider by name."""
    provider = provider.lower()
    if provider == "mock":
        return MockProvider(model=model, **kwargs)
    if provider == "openai":
        return OpenAIProvider(model=model, api_key=api_key, **kwargs)
    if provider == "anthropic":
        return AnthropicProvider(model=model, api_key=api_key, **kwargs)
    if provider == "gemini":
        return GeminiProvider(model=model, api_key=api_key, **kwargs)
    if provider == "ollama":
        return OllamaProvider(model=model, api_key=api_key, **kwargs)
    raise ValueError(f"Unknown LLM provider: {provider}")
