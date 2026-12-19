"""Tests for the built-in tools and registry."""

from __future__ import annotations

from typing import Any

import pytest

from tools.registry import Tool, ToolRegistry, ToolResult
from tools.builtin import (
    CalculatorTool,
    WebSearchTool,
    FilesystemTool,
    SystemCommandTool,
)


class TestCalculator:
    def test_basic_math(self):
        tool = CalculatorTool()
        assert tool.run(expression="2 + 2").output == "4"
        assert tool.run(expression="25 + 17 * 2").output == "59"
        assert tool.run(expression="10 / 4").output == "2.5"

    def test_missing_expression(self):
        result = CalculatorTool().run()
        assert not result.ok
        assert "expression" in result.error.lower()

    def test_rejects_code(self):
        result = CalculatorTool().run(expression="__import__('os').system('echo hi')")
        assert not result.ok

    def test_rejects_division_by_zero(self):
        result = CalculatorTool().run(expression="1 / 0")
        assert not result.ok


class TestFilesystem:
    def test_list_and_read(self, tmp_path):
        (tmp_path / "hello.txt").write_text("hello world", encoding="utf-8")
        tool = FilesystemTool(root=str(tmp_path))

        listed = tool.run(action="list")
        assert listed.ok
        assert "hello.txt" in listed.output

        read = tool.run(action="read", path="hello.txt")
        assert read.ok
        assert read.output == "hello world"

    def test_path_escape_blocked(self, tmp_path):
        tool = FilesystemTool(root=str(tmp_path))
        result = tool.run(action="read", path="../../etc/hosts")
        assert not result.ok
        assert "escapes" in result.error.lower()

    def test_missing_file(self, tmp_path):
        tool = FilesystemTool(root=str(tmp_path))
        assert not tool.run(action="read", path="missing.txt").ok


class TestSystemCommand:
    def test_allowed_command(self):
        tool = SystemCommandTool(allow_list=["echo"])
        result = tool.run(command="echo hello")
        assert result.ok
        assert "hello" in result.output

    def test_disallowed_command(self):
        tool = SystemCommandTool(allow_list=["ls"])
        result = tool.run(command="rm -rf /")
        assert not result.ok
        assert "allow list" in result.error.lower()

    def test_empty_command(self):
        tool = SystemCommandTool(allow_list=["ls"])
        assert not tool.run(command="").ok


class TestCalculatorSafety:
    def test_whitespace_expression(self):
        result = CalculatorTool().run(expression="   ")
        assert not result.ok


class _BoomTool(Tool):
    def __init__(self):
        super().__init__(
            name="boom",
            description="Always fails",
            parameters={"type": "object", "properties": {}},
        )

    def run(self, **kwargs: Any) -> ToolResult:
        raise RuntimeError("kaboom")


class TestRegistry:
    def test_register_and_run(self):
        reg = ToolRegistry()
        reg.register(CalculatorTool())
        assert "calculator" in reg.list_tools()
        result = reg.run("calculator", expression="1+1")
        assert result.ok and result.output == "2"

    def test_unknown_tool(self):
        reg = ToolRegistry()
        result = reg.run("does_not_exist")
        assert not result.ok
        assert "Unknown tool" in result.error

    def test_exceptions_are_captured(self):
        reg = ToolRegistry()
        reg.register(_BoomTool())
        result = reg.run("boom")
        assert not result.ok
        assert "kaboom" in result.error

    def test_definitions_shape(self):
        reg = ToolRegistry()
        reg.register(CalculatorTool())
        defs = reg.definitions()
        assert defs[0]["type"] == "function"
        assert defs[0]["function"]["name"] == "calculator"
        assert "parameters" in defs[0]["function"]
