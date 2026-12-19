"""Plugin loader for the personal assistant.

Plugins are Python modules inside the configured plugins directory. Each
plugin module must expose a function:

    def register(registry: ToolRegistry) -> None:
        ...

It can then register one or more Tool instances (subclasses of
tools.registry.Tool) so the assistant can use them.
"""

from __future__ import annotations

import importlib.util
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from tools.registry import ToolRegistry


@dataclass
class PluginInfo:
    name: str
    path: str
    loaded: bool
    error: str = ""


@dataclass
class PluginLoadReport:
    plugins: list[PluginInfo] = field(default_factory=list)

    @property
    def loaded(self) -> list[PluginInfo]:
        return [p for p in self.plugins if p.loaded]

    @property
    def failed(self) -> list[PluginInfo]:
        return [p for p in self.plugins if not p.loaded]

    def __str__(self) -> str:
        lines = [f"Loaded {len(self.loaded)} plugin(s), {len(self.failed)} failed"]
        for p in self.plugins:
            status = "OK" if p.loaded else f"FAILED: {p.error}"
            lines.append(f"  - {p.name} [{status}]")
        return "\n".join(lines)


class PluginLoader:
    def __init__(self, plugins_dir: str | Path):
        self.plugins_dir = Path(plugins_dir)

    def discover(self) -> list[Path]:
        """Find plugin modules: *.py files except special/private ones."""
        if not self.plugins_dir.is_dir():
            return []
        return sorted(
            p
            for p in self.plugins_dir.glob("*.py")
            if p.name not in {"__init__.py", "loader.py", "mcp_host.py"}
            and not p.name.startswith("_")
        )

    def load_all(self, registry: ToolRegistry) -> PluginLoadReport:
        report = PluginLoadReport()
        for path in self.discover():
            info = self._load_one(path, registry)
            report.plugins.append(info)
        return report

    def _load_one(self, path: Path, registry: ToolRegistry) -> PluginInfo:
        name = path.stem
        try:
            spec = importlib.util.spec_from_file_location(
                f"assistant_plugins.{name}", path
            )
            if spec is None or spec.loader is None:
                return PluginInfo(name=name, path=str(path), loaded=False, error="Could not create import spec")
            module = importlib.util.module_from_spec(spec)
            # Dataclasses (and typing helpers) look the module up in sys.modules.
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)  # type: ignore[union-attr]
            except BaseException:
                sys.modules.pop(spec.name, None)
                raise

            register = getattr(module, "register", None)
            if not callable(register):
                return PluginInfo(
                    name=name,
                    path=str(path),
                    loaded=False,
                    error="Plugin has no register(registry) function",
                )
            register(registry)
            return PluginInfo(name=name, path=str(path), loaded=True)
        except Exception as exc:  # noqa: BLE001
            return PluginInfo(
                name=name,
                path=str(path),
                loaded=False,
                error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}",
            )
