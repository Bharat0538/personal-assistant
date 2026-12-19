"""Screen control plugin (macOS): list displays, open apps/URLs on a named screen,
and move windows between screens.

Screens can be given friendly aliases in ``config.yaml``::

    screens:
      A: 1            # display index (as shown by list_screens)
      B: "LG HDR 4K"  # or the display's name
      main: 1

Without aliases you can still say "1", "2", "main" or the display name.

Security notes: every subprocess uses ``shell=False`` with argv lists, and
user-supplied text (app names, URLs) is passed to AppleScript as ``argv``
items, never interpolated into script source. The mutating tools require
human confirmation. Moving windows needs Accessibility permission for the
terminal/app running the assistant (System Settings > Privacy & Security).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from tools.registry import Tool, ToolResult

BASE_DIR = Path(__file__).resolve().parents[1]

# JXA: dump every NSScreen frame (bottom-left origin, points).
_JXA_LIST_SCREENS = r"""
ObjC.import('AppKit');
var out = [];
var screens = $.NSScreen.screens;
for (var i = 0; i < screens.count; i++) {
  var s = screens.objectAtIndex(i);
  var f = s.frame;
  out.push({name: ObjC.unwrap(s.localizedName), x: f.origin.x, y: f.origin.y,
            width: f.size.width, height: f.size.height});
}
JSON.stringify(out);
"""

# AppleScript: move the frontmost window of process `app` to (x, y).
_AS_MOVE_WINDOW = """
on run argv
  set appName to item 1 of argv
  set px to (item 2 of argv) as integer
  set py to (item 3 of argv) as integer
  tell application "System Events"
    if not (exists process appName) then error "App is not running: " & appName
    tell process appName
      if (count of windows) is 0 then error "App has no open window: " & appName
      set position of window 1 to {px, py}
    end tell
  end tell
end run
"""

Runner = Callable[[list[str]], "subprocess.CompletedProcess[str]"]


def _default_runner(argv: list[str]) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(argv, shell=False, capture_output=True, text=True, timeout=20)


@dataclass
class Screen:
    index: int  # 1-based
    name: str
    x: int  # top-left origin, global coordinates (System Events convention)
    y: int
    width: int
    height: int


def _to_top_left(raw: list[dict[str, Any]]) -> list[Screen]:
    """Convert NSScreen frames (bottom-left origin) to top-left global coords."""
    if not raw:
        return []
    primary_height = raw[0]["height"]  # NSScreen.screens[0] is the primary display
    screens = []
    for i, s in enumerate(raw, start=1):
        top = primary_height - (s["y"] + s["height"])
        screens.append(
            Screen(i, str(s.get("name") or f"Display {i}"), int(s["x"]), int(top),
                   int(s["width"]), int(s["height"]))
        )
    return screens


def resolve_screen(
    screens: list[Screen], target: str, aliases: dict[str, Any] | None = None
) -> Screen:
    """Resolve an alias, index, 'main', or display name to a Screen."""
    if not screens:
        raise ValueError("No displays detected")
    key = str(target).strip()
    lowered = key.lower()
    for alias, value in (aliases or {}).items():
        if str(alias).strip().lower() == lowered:
            key = str(value).strip()
            lowered = key.lower()
            break
    if lowered in {"main", "primary"}:
        return screens[0]
    if lowered.isdigit():
        idx = int(lowered)
        if 1 <= idx <= len(screens):
            return screens[idx - 1]
        raise ValueError(f"No screen with index {idx} (have {len(screens)})")
    matches = [s for s in screens if lowered in s.name.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"'{target}' is ambiguous; use a screen index")
    raise ValueError(f"Unknown screen '{target}'")


def _load_aliases(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (BASE_DIR / "config.yaml")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}
    screens = data.get("screens") or {}
    return screens if isinstance(screens, dict) else {}


def _load_exclude_apps(config_path: Path | None = None) -> list[str]:
    path = config_path or (BASE_DIR / "config.yaml")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return []
    raw = data.get("screen_exclude_apps") or []
    return [str(a) for a in raw] if isinstance(raw, list) else []


class ScreenService:
    def __init__(
        self,
        runner: Runner = _default_runner,
        aliases: dict[str, Any] | None = None,
        exclude_apps: list[str] | None = None,
    ):
        self._run = runner
        self.aliases = _load_aliases() if aliases is None else aliases
        excl = _load_exclude_apps() if exclude_apps is None else exclude_apps
        self.exclude_apps = {a.strip().lower() for a in excl if a and a.strip()}

    def is_excluded(self, app: str | None) -> bool:
        """Apps on the exclude list (e.g. password managers, banking) are never moved or opened."""
        return bool(app) and app.strip().lower() in self.exclude_apps

    def list_screens(self) -> list[Screen]:
        if sys.platform != "darwin":
            raise RuntimeError("Screen control is only implemented for macOS")
        proc = self._run(["osascript", "-l", "JavaScript", "-e", _JXA_LIST_SCREENS])
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "Failed to list displays")
        return _to_top_left(json.loads(proc.stdout))

    def open_on_screen(self, screen: Screen, app: str | None, url: str | None) -> None:
        if self.is_excluded(app):
            raise RuntimeError(f"{app} is on the screen-control exclude list")
        argv = ["open"]
        if app:
            argv += ["-a", app]
        if url:
            argv.append(url)
        proc = self._run(argv)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "open failed")
        if app:
            time.sleep(1.5)  # let the window appear
            self.move_window(app, screen)

    def move_window(self, app: str, screen: Screen) -> None:
        if self.is_excluded(app):
            raise RuntimeError(f"{app} is on the screen-control exclude list")
        # Offset slightly so the title bar stays below the menu bar.
        px, py = screen.x + 40, screen.y + 60
        proc = self._run(["osascript", "-e", _AS_MOVE_WINDOW, app, str(px), str(py)])
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "Could not move window")


def _validate_url(url: str) -> str | None:
    if url.startswith(("http://", "https://")):
        return None
    return "Only http(s) URLs are allowed"


def _validate_app(app: str) -> str | None:
    if not app or len(app) > 100 or app.startswith("-") or "\n" in app or "/" in app:
        return "Invalid app name"
    return None


class ListScreensTool(Tool):
    def __init__(self, svc: ScreenService) -> None:
        self.svc = svc
        super().__init__(
            name="list_screens",
            description="List connected displays (index, name, size, position) and configured screen aliases.",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        )

    def run(self, **kwargs: Any) -> ToolResult:
        try:
            screens = self.svc.list_screens()
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=str(exc))
        lines = [f"{s.index}. {s.name} {s.width}x{s.height} at ({s.x},{s.y})" for s in screens]
        if self.svc.aliases:
            lines.append("Aliases: " + ", ".join(f"{k}->{v}" for k, v in self.svc.aliases.items()))
        return ToolResult(ok=True, output="\n".join(lines), data=[s.__dict__ for s in screens])


class OpenOnScreenTool(Tool):
    def __init__(self, svc: ScreenService) -> None:
        self.svc = svc
        super().__init__(
            name="open_on_screen",
            description=(
                "Open an application and/or an http(s) URL and place its window on a named screen "
                "(alias, index, 'main', or display name)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "screen": {"type": "string", "description": "Target screen"},
                    "app": {"type": "string", "description": "Application name, e.g. Safari"},
                    "url": {"type": "string", "description": "Optional http(s) URL to open"},
                },
                "required": ["screen"],
                "additionalProperties": False,
            },
            requires_confirmation=True,
        )

    def run(self, **kwargs: Any) -> ToolResult:
        app = (kwargs.get("app") or "").strip()
        url = (kwargs.get("url") or "").strip()
        if not app and not url:
            return ToolResult(ok=False, error="Provide an app and/or a url")
        if app and (err := _validate_app(app)):
            return ToolResult(ok=False, error=err)
        if url and (err := _validate_url(url)):
            return ToolResult(ok=False, error=err)
        try:
            screen = resolve_screen(self.svc.list_screens(), kwargs.get("screen", ""), self.svc.aliases)
            self.svc.open_on_screen(screen, app or None, url or None)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=str(exc))
        what = " ".join(x for x in (app, url) if x)
        note = "" if app else " (no app given, so the window was not moved)"
        return ToolResult(ok=True, output=f"Opened {what} on screen {screen.index} ({screen.name}){note}")


class MoveWindowTool(Tool):
    def __init__(self, svc: ScreenService) -> None:
        self.svc = svc
        super().__init__(
            name="move_window_to_screen",
            description="Move the front window of a running application to a named screen.",
            parameters={
                "type": "object",
                "properties": {
                    "screen": {"type": "string", "description": "Target screen"},
                    "app": {"type": "string", "description": "Running application name"},
                },
                "required": ["screen", "app"],
                "additionalProperties": False,
            },
            requires_confirmation=True,
        )

    def run(self, **kwargs: Any) -> ToolResult:
        app = (kwargs.get("app") or "").strip()
        if err := _validate_app(app):
            return ToolResult(ok=False, error=err)
        try:
            screen = resolve_screen(self.svc.list_screens(), kwargs.get("screen", ""), self.svc.aliases)
            self.svc.move_window(app, screen)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=str(exc))
        return ToolResult(ok=True, output=f"Moved {app} to screen {screen.index} ({screen.name})")


def register(registry: Any) -> None:
    svc = ScreenService()
    registry.register(ListScreensTool(svc))
    registry.register(OpenOnScreenTool(svc))
    registry.register(MoveWindowTool(svc))
