"""Tests for Anthropic message/tool format conversion (no SDK needed)."""

from __future__ import annotations

import json

from assistant.llm import LLMMessage, AnthropicProvider


def test_convert_tools():
    openai_tools = [{
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Do math",
            "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}},
        },
    }]
    converted = AnthropicProvider._convert_tools(openai_tools)
    assert converted[0]["name"] == "calculator"
    assert converted[0]["description"] == "Do math"
    assert "input_schema" in converted[0]
    assert "function" not in converted[0]


def test_convert_simple_messages():
    messages = [
        LLMMessage(role="system", content="sys1"),
        LLMMessage(role="system", content="sys2"),
        LLMMessage(role="user", content="hi"),
        LLMMessage(role="assistant", content="hello"),
    ]
    system, converted = AnthropicProvider._convert_messages(messages)
    assert "sys1" in system and "sys2" in system
    assert converted == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_convert_tool_call_and_result():
    messages = [
        LLMMessage(role="user", content="what is 2+2"),
        LLMMessage(
            role="assistant",
            content="let me calculate",
            tool_calls=[{
                "id": "toolu_1",
                "type": "function",
                "function": {"name": "calculator", "arguments": json.dumps({"expression": "2+2"})},
            }],
        ),
        LLMMessage(
            role="tool",
            name="calculator",
            tool_call_id="toolu_1",
            content='{"ok": true, "output": "4", "error": "", "data": 4}',
        ),
    ]
    _system, converted = AnthropicProvider._convert_messages(messages)
    assert converted[0] == {"role": "user", "content": "what is 2+2"}
    assistant = converted[1]
    assert assistant["role"] == "assistant"
    block_types = [b["type"] for b in assistant["content"]]
    assert block_types == ["text", "tool_use"]
    tool_use = assistant["content"][1]
    assert tool_use["id"] == "toolu_1"
    assert tool_use["name"] == "calculator"
    assert tool_use["input"] == {"expression": "2+2"}

    result_msg = converted[2]
    assert result_msg["role"] == "user"
    assert result_msg["content"][0]["type"] == "tool_result"
    assert result_msg["content"][0]["tool_use_id"] == "toolu_1"


def test_consecutive_user_messages_merged():
    messages = [
        LLMMessage(role="user", content="one"),
        LLMMessage(role="user", content="two"),
    ]
    _system, converted = AnthropicProvider._convert_messages(messages)
    assert len(converted) == 1
    assert converted[0]["role"] == "user"
    assert "one" in converted[0]["content"]
    assert "two" in converted[0]["content"]
