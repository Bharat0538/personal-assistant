"""Scriptable, deterministic LLM provider for offline tests and red-team evals.

Unlike `MockProvider` (a keyword demo), `ScriptedProvider` replays a fixed
script of responses, so tests can assert exactly what the orchestrator sends
to the model and how it reacts to tool calls. Nothing here touches the network.

A script item may be:
- an `LLMResponse` (returned as-is),
- a `str` (returned as plain assistant text),
- a callable `f(messages, tools) -> LLMResponse | str` for dynamic replies.

When the script is exhausted the provider returns a fixed "script exhausted"
reply, so a runaway loop in the code under test ends deterministically.
"""

from __future__ import annotations

from typing import Any, Callable, Iterator, Union

from assistant.llm import LLMMessage, LLMProvider, LLMResponse, StreamEvent

ScriptItem = Union[LLMResponse, str, Callable[[list[LLMMessage], Any], Union[LLMResponse, str]]]

EXHAUSTED_TEXT = "[scripted provider: script exhausted]"


def tool_call(name: str, arguments: dict[str, Any] | None = None, call_id: str = "call_1") -> dict[str, Any]:
    """Build an OpenAI-style tool call dict."""
    import json

    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments or {})},
    }


class ScriptedProvider(LLMProvider):
    def __init__(self, script: list[ScriptItem] | None = None, model: str = "scripted-model", **kwargs: Any):
        super().__init__(model=model, **kwargs)
        self._script: list[ScriptItem] = list(script or [])
        self.calls: list[dict[str, Any]] = []  # recorded requests for assertions

    def supports_tools(self) -> bool:
        return True

    def remaining(self) -> int:
        return len(self._script)

    def chat(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": [m.to_dict() for m in messages],
                "tool_names": sorted(
                    t.get("function", {}).get("name", "") for t in (tools or []) if isinstance(t, dict)
                ),
            }
        )
        if not self._script:
            return LLMResponse(content=EXHAUSTED_TEXT, provider="scripted", model=self.model)
        item = self._script.pop(0)
        if callable(item):
            item = item(messages, tools)
        if isinstance(item, str):
            return LLMResponse(content=item, provider="scripted", model=self.model)
        if item.provider == "":
            item.provider = "scripted"
        if item.model == "":
            item.model = self.model
        return item

    def chat_stream(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Iterator[StreamEvent]:
        resp = self.chat(messages, tools=tools, temperature=temperature, max_tokens=max_tokens)
        if resp.content and not resp.tool_calls:
            yield StreamEvent(type="text_delta", text=resp.content)
        yield StreamEvent(type="done", response=resp)
