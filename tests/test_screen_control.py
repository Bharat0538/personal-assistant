import json
import subprocess
import sys

import pytest

from plugins import screen_control as sc
from tools.registry import ToolRegistry

RAW = [
    {"name": "Built-in", "x": 0, "y": 0, "width": 1440, "height": 900},
    {"name": "LG HDR 4K", "x": 1440, "y": 100, "width": 2560, "height": 1440},
]


def fake_runner(calls):
    def run(argv):
        calls.append(argv)
        out = json.dumps(RAW) if argv[0] == "osascript" and "-l" in argv else ""
        return subprocess.CompletedProcess(argv, 0, out, "")
    return run


@pytest.fixture
def darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")


def test_top_left_conversion():
    s = sc._to_top_left(RAW)
    assert (s[0].x, s[0].y) == (0, 0)
    assert (s[1].x, s[1].y) == (1440, 900 - (100 + 1440))


def test_resolve_alias_index_name():
    s = sc._to_top_left(RAW)
    aliases = {"A": 1, "B": "LG"}
    assert sc.resolve_screen(s, "a", aliases).index == 1
    assert sc.resolve_screen(s, "B", aliases).index == 2
    assert sc.resolve_screen(s, "2").index == 2
    assert sc.resolve_screen(s, "main").index == 1
    with pytest.raises(ValueError):
        sc.resolve_screen(s, "9")
    with pytest.raises(ValueError):
        sc.resolve_screen(s, "nope")


def test_open_on_screen_moves_window(darwin, monkeypatch):
    monkeypatch.setattr(sc.time, "sleep", lambda _s: None)
    calls = []
    svc = sc.ScreenService(fake_runner(calls), aliases={"B": 2})
    reg = ToolRegistry()
    reg.register(sc.OpenOnScreenTool(svc))
    assert reg.get("open_on_screen").requires_confirmation
    res = reg.run("open_on_screen", screen="B", app="Safari", url="https://example.com")
    assert res.ok, res.error
    assert ["open", "-a", "Safari", "https://example.com"] in calls
    move = calls[-1]
    assert move[0] == "osascript" and move[-3:] == ["Safari", "1480", str(sc._to_top_left(RAW)[1].y + 60)]


def test_rejects_bad_input(darwin):
    svc = sc.ScreenService(fake_runner([]), aliases={})
    t = sc.OpenOnScreenTool(svc)
    assert not t.run(screen="1", url="file:///etc/passwd").ok
    assert not t.run(screen="1", app="-a evil").ok
    assert not t.run(screen="1").ok
    assert not sc.MoveWindowTool(svc).run(screen="1", app="a/b").ok


def test_list_screens(darwin):
    svc = sc.ScreenService(fake_runner([]), aliases={"A": 1})
    res = sc.ListScreensTool(svc).run()
    assert res.ok and "LG HDR 4K" in res.output and "A->1" in res.output
