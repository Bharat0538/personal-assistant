"""Provider tests with fake SDK clients (no network calls)."""

from __future__ import annotations

from types import SimpleNamespace

from assistant.llm import AnthropicProvider, LLMMessage, OpenAIProvider


def _tool_def():
    return [{
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "math",
            "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}},
        },
    }]


def test_openai_parses_content_and_tool_calls():
    provider = OpenAIProvider("gpt-4o-mini", api_key="test-key")
    captured: dict = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(
                    content="Let me calculate.",
                    tool_calls=[SimpleNamespace(
                        id="call_1",
                        type="function",
                        function=SimpleNamespace(
                            name="calculator", arguments='{"expression": "1+1"}'
                        ),
                    )],
                ))],
            )

    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )

    resp = provider.chat(
        [LLMMessage(role="user", content="what is 1+1")], tools=_tool_def()
    )
    assert resp.content == "Let me calculate."
    assert resp.tool_calls[0]["id"] == "call_1"
    assert resp.tool_calls[0]["function"]["name"] == "calculator"
    assert resp.tool_calls[0]["function"]["arguments"] == '{"expression": "1+1"}'
    assert resp.provider == "openai"
    assert captured["tools"] == _tool_def()
    assert captured["model"] == "gpt-4o-mini"


def test_openai_serialises_tool_call_id():
    provider = OpenAIProvider("gpt-4o-mini", api_key="test-key")
    captured: dict = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(
                    content="Done", tool_calls=None
                ))]
            )

    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    provider.chat([
        LLMMessage(role="user", content="hi"),
        LLMMessage(
            role="assistant", content="",
            tool_calls=[{
                "id": "call_1", "type": "function",
                "function": {"name": "calculator", "arguments": "{}"},
            }],
        ),
        LLMMessage(role="tool", content="{}", tool_call_id="call_1", name="calculator"),
    ])
    sent = captured["messages"]
    assert sent[-1]["role"] == "tool"
    assert sent[-1]["tool_call_id"] == "call_1"


def test_anthropic_parses_text_and_tool_use():
    provider = AnthropicProvider("claude-3-5-haiku-20241022", api_key="test-key")
    captured: dict = {}

    class FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(content=[
                SimpleNamespace(type="text", text="Hello. "),
                SimpleNamespace(
                    type="tool_use", id="toolu_1", name="calculator",
                    input={"expression": "1+1"},
                ),
            ])

    provider._client = SimpleNamespace(messages=FakeMessages())
    resp = provider.chat(
        [
            LLMMessage(role="system", content="sys"),
            LLMMessage(role="user", content="hi"),
        ],
        tools=_tool_def(),
    )
    assert resp.content == "Hello. "
    assert resp.tool_calls[0]["id"] == "toolu_1"
    assert resp.tool_calls[0]["function"]["name"] == "calculator"
    assert captured["system"] == "sys"
    assert captured["tools"][0]["input_schema"]["type"] == "object"
    assert "function" not in captured["tools"][0]
