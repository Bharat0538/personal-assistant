"""Tests for the mock LLM provider and message serialisation."""

from __future__ import annotations

import json

import pytest

from assistant.llm import create_provider, LLMMessage, MockProvider


def test_create_provider_mock():
    provider = create_provider("mock", "test-model")
    assert isinstance(provider, MockProvider)
    assert provider.supports_tools()


def test_create_provider_unknown():
    try:
        create_provider("nope", "m")
    except ValueError as exc:
        assert "Unknown" in str(exc)
    else:
        pytest.fail("expected ValueError")


def _user(text: str) -> list[LLMMessage]:
    return [LLMMessage(role="user", content=text)]


def test_mock_math_tool_call():
    provider = MockProvider()
    resp = provider.chat(_user("What is 25 + 17 * 2?"))
    assert resp.tool_calls
    fn = resp.tool_calls[0]["function"]
    assert fn["name"] == "calculator"
    args = json.loads(fn["arguments"])
    assert "expression" in args


def test_mock_plain_chat():
    provider = MockProvider()
    resp = provider.chat(_user("Hello there"))
    assert not resp.tool_calls
    assert "Hello there" in resp.content


def test_mock_tool_result_synthesis():
    provider = MockProvider()
    messages = [
        LLMMessage(role="user", content="What is 2+2?"),
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[{
                "id": "call_1",
                "type": "function",
                "function": {"name": "calculator", "arguments": '{"expression":"2+2"}'},
            }],
        ),
        LLMMessage(
            role="tool",
            name="calculator",
            tool_call_id="call_1",
            content='{"ok": true, "output": "4", "error": "", "data": 4}',
        ),
    ]
    resp = provider.chat(messages)
    assert not resp.tool_calls
    assert "4" in resp.content


def test_mock_time_tool_requires_availability():
    provider = MockProvider()
    time_def = {"type": "function", "function": {"name": "time_now"}}
    resp = provider.chat(_user("What time is it?"), tools=[time_def])
    assert resp.tool_calls[0]["function"]["name"] == "time_now"

    resp2 = provider.chat(_user("What time is it?"), tools=[])
    assert not resp2.tool_calls


def test_message_serialisation():
    msg = LLMMessage(role="tool", content="{}", name="calc", tool_call_id="abc")
    d = msg.to_dict()
    assert d["role"] == "tool"
    assert d["tool_call_id"] == "abc"
    assert d["name"] == "calc"
