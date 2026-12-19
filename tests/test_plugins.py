"""Tests for the plugin loader."""

from __future__ import annotations

from pathlib import Path

from plugins.loader import PluginLoader
from tools.registry import ToolRegistry


VALID_PLUGIN = '''
from tools.registry import Tool, ToolResult

class EchoTool(Tool):
    def __init__(self):
        super().__init__(
            name="echo_plugin",
            description="Echo text",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        )

    def run(self, **kwargs):
        return ToolResult(ok=True, output=kwargs.get("text", ""))


def register(registry):
    registry.register(EchoTool())
'''

NO_REGISTER_PLUGIN = '''
# This plugin forgot to define register()
VALUE = 42
'''

BROKEN_PLUGIN = '''
def register(registry):
    this is a syntax error
'''


def test_load_valid_plugin(tmp_path):
    (tmp_path / "echo_plugin.py").write_text(VALID_PLUGIN, encoding="utf-8")
    reg = ToolRegistry()
    report = PluginLoader(tmp_path).load_all(reg)
    assert len(report.loaded) == 1
    assert report.plugins[0].name == "echo_plugin"
    assert "echo_plugin" in reg.list_tools()
    assert reg.run("echo_plugin", text="hi").output == "hi"


def test_invalid_and_broken_plugins_reported(tmp_path):
    (tmp_path / "no_register.py").write_text(NO_REGISTER_PLUGIN, encoding="utf-8")
    (tmp_path / "broken.py").write_text(BROKEN_PLUGIN, encoding="utf-8")
    reg = ToolRegistry()
    report = PluginLoader(tmp_path).load_all(reg)
    assert len(report.loaded) == 0
    assert len(report.failed) == 2
    names = {p.name for p in report.failed}
    assert names == {"no_register", "broken"}


def test_discover_skips_special_files(tmp_path):
    (tmp_path / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "loader.py").write_text("", encoding="utf-8")
    (tmp_path / "_private.py").write_text("", encoding="utf-8")
    (tmp_path / "real.py").write_text(VALID_PLUGIN, encoding="utf-8")
    discovered = PluginLoader(tmp_path).discover()
    assert [p.name for p in discovered] == ["real.py"]


def test_missing_plugins_dir_is_ok(tmp_path):
    report = PluginLoader(tmp_path / "does_not_exist").load_all(ToolRegistry())
    assert report.plugins == []


def test_example_plugin_loads(tmp_path):
    project_plugins = Path(__file__).resolve().parents[1] / "plugins"
    reg = ToolRegistry()
    report = PluginLoader(project_plugins).load_all(reg)
    assert any(p.name == "example_plugin" for p in report.loaded)
    assert "time_now" in reg.list_tools()
    assert "word_count" in reg.list_tools()


def test_real_plugins_dir_loads_without_failures():
    from pathlib import Path

    from plugins.loader import PluginLoader
    from tools.registry import ToolRegistry

    reg = ToolRegistry()
    report = PluginLoader(Path(__file__).resolve().parents[1] / "plugins").load_all(reg)
    assert not report.failed, str(report)
    assert "list_screens" in reg.list_tools()
