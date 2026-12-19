"""Built-in tools for the personal assistant (hardened per OWASP 2026)."""

from __future__ import annotations

import ast
import fnmatch
import html as html_lib
import operator
import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

from tools.registry import Tool, ToolResult

# --------------------------------------------------------------------------- #
# Safe AST math evaluator (replaces eval() to prevent code exec & 9**9**9 DoS)
# --------------------------------------------------------------------------- #
_MAX_EXPR_LENGTH = 256
_MAX_AST_DEPTH = 20
_MAX_EXPONENT = 100
_MAX_MAGNITUDE = 1e100

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _check_magnitude(val: int | float) -> int | float:
    if abs(val) > _MAX_MAGNITUDE:
        raise ValueError("Numeric result exceeds allowed magnitude")
    return val


def _eval_ast_node(node: ast.AST, depth: int = 0) -> int | float:
    if depth > _MAX_AST_DEPTH:
        raise ValueError("Expression nesting depth exceeds limit")
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are allowed")
        return _check_magnitude(node.value)
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
        return _check_magnitude(op(_eval_ast_node(node.operand, depth + 1)))
    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, depth + 1)
        right = _eval_ast_node(node.right, depth + 1)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise ValueError(
                    f"Exponent magnitude {abs(right)} exceeds limit ({_MAX_EXPONENT})"
                )
            return _check_magnitude(left ** right)
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Disallowed operator: {type(node.op).__name__}")
        return _check_magnitude(op(left, right))
    raise ValueError(f"Disallowed syntax element: {type(node).__name__}")


def safe_eval_math(expression: str) -> int | float:
    """Safely evaluate a basic arithmetic expression via Python AST."""
    expr = expression.strip()
    if not expr:
        raise ValueError("Empty expression")
    if len(expr) > _MAX_EXPR_LENGTH:
        raise ValueError(f"Expression length exceeds limit ({_MAX_EXPR_LENGTH})")
    tree = ast.parse(expr, mode="eval")
    return _eval_ast_node(tree)


class CalculatorTool(Tool):
    """Evaluate a mathematical expression safely via AST."""

    def __init__(self) -> None:
        super().__init__(
            name="calculator",
            description="Evaluate a mathematical expression and return the result.",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression to evaluate, e.g. '25 + 17'",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        )

    def run(self, **kwargs: Any) -> ToolResult:
        expression = kwargs.get("expression", "")
        if not isinstance(expression, str) or not expression.strip():
            return ToolResult(ok=False, error="No expression provided")
        try:
            result = safe_eval_math(expression)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=f"Calculation error: {exc}")
        return ToolResult(ok=True, output=str(result), data=result)


class WebSearchTool(Tool):
    """Pluggable web search tool supporting Brave Search API, Tavily, and DuckDuckGo."""

    def __init__(
        self,
        provider: str = "auto",
        *,
        api_key: str | None = None,
    ) -> None:
        self.search_provider = (provider or "auto").lower()
        self.api_key = api_key or ""
        super().__init__(
            name="web_search",
            description="Search the web for a query and return a summary of results.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            untrusted_output=True,
        )

    def _resolve_backend(self) -> tuple[str, str]:
        if self.search_provider == "brave":
            return "brave", self.api_key or os.environ.get("BRAVE_API_KEY", "")
        if self.search_provider == "tavily":
            return "tavily", self.api_key or os.environ.get("TAVILY_API_KEY", "")
        if self.search_provider == "ddg":
            return "ddg", ""
        brave_key = os.environ.get("BRAVE_API_KEY", "")
        if brave_key:
            return "brave", brave_key
        tavily_key = os.environ.get("TAVILY_API_KEY", "")
        if tavily_key:
            return "tavily", tavily_key
        return "ddg", ""

    def run(self, **kwargs: Any) -> ToolResult:
        query = kwargs.get("query", "")
        if not query:
            return ToolResult(ok=False, error="No query provided")
        backend, key = self._resolve_backend()
        try:
            if backend == "brave":
                if not key:
                    return ToolResult(ok=False, error="BRAVE_API_KEY is not configured")
                results = self._search_brave(query, key)
            elif backend == "tavily":
                if not key:
                    return ToolResult(ok=False, error="TAVILY_API_KEY is not configured")
                results = self._search_tavily(query, key)
            else:
                results = self._search_ddg(query)

            if not results:
                return ToolResult(
                    ok=True,
                    output=f"No results found for: {query}",
                    data=[],
                )
            lines = [
                f"- {r['title']}: {r['snippet']}" if r["snippet"] else f"- {r['title']}"
                for r in results[:5]
            ]
            return ToolResult(
                ok=True,
                output="Search results for '" + query + "':\n" + "\n".join(lines),
                data=results,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                ok=False,
                error=f"Web search failed ({backend}): {exc}",
            )

    @classmethod
    def _search_brave(cls, query: str, api_key: str) -> list[dict[str, str]]:
        import json as _json
        import urllib.parse
        import urllib.request

        url = (
            "https://api.search.brave.com/res/v1/web/search?q="
            + urllib.parse.quote(query)
            + "&count=5"
        )
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": api_key,
            },
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = _json.loads(resp.read().decode("utf-8", errors="replace"))
        return cls._parse_brave_json(payload)

    @staticmethod
    def _parse_brave_json(payload: dict[str, Any]) -> list[dict[str, str]]:
        items = payload.get("web", {}).get("results", []) or []
        return [
            {
                "title": str(it.get("title", "")).strip(),
                "url": str(it.get("url", "")).strip(),
                "snippet": str(it.get("description", "")).strip(),
            }
            for it in items
            if it.get("title")
        ]

    @classmethod
    def _search_tavily(cls, query: str, api_key: str) -> list[dict[str, str]]:
        import json as _json
        import urllib.request

        body = _json.dumps(
            {
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": 5,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.tavily.com/search",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = _json.loads(resp.read().decode("utf-8", errors="replace"))
        return cls._parse_tavily_json(payload)

    @staticmethod
    def _parse_tavily_json(payload: dict[str, Any]) -> list[dict[str, str]]:
        items = payload.get("results", []) or []
        return [
            {
                "title": str(it.get("title", "")).strip(),
                "url": str(it.get("url", "")).strip(),
                "snippet": str(it.get("content", "")).strip(),
            }
            for it in items
            if it.get("title")
        ]

    @classmethod
    def _search_ddg(cls, query: str) -> list[dict[str, str]]:
        import urllib.parse
        import urllib.request

        url = "https://duckduckgo.com/html/?q=" + urllib.parse.quote(query)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 PersonalAssistant/1.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        return cls._extract_results(html)

    @staticmethod
    def _strip_tags(fragment: str) -> str:
        return html_lib.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()

    @classmethod
    def _extract_results(cls, html: str) -> list[dict[str, str]]:
        """Extract result titles, URLs, and snippets from DuckDuckGo HTML."""
        links = list(
            re.finditer(
                r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                html,
                flags=re.DOTALL,
            )
        )
        snippets = [
            cls._strip_tags(m.group(1))
            for m in re.finditer(
                r'class="result__snippet"[^>]*>(.*?)</(?:a|div|span)>',
                html,
                flags=re.DOTALL,
            )
        ]
        results: list[dict[str, str]] = []
        for idx, m in enumerate(links):
            url = html_lib.unescape(m.group(1))
            title = cls._strip_tags(m.group(2))
            snippet = snippets[idx] if idx < len(snippets) else ""
            results.append({"title": title, "url": url, "snippet": snippet})
        return results


# Default secret/sensitive path patterns blocked from LLM filesystem reads
DEFAULT_BLOCKED_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    ".git",
    "*.pem",
    "*.key",
    "id_rsa*",
    "id_ed25519*",
    "credentials*",
    "secrets*",
)


class FilesystemTool(Tool):
    """Read files and list directories within a symlink-safe sandboxed root."""

    def __init__(
        self,
        root: str | None = None,
        *,
        blocked_patterns: list[str] | tuple[str, ...] | None = None,
        max_file_bytes: int = 256 * 1024,
    ) -> None:
        self.root_path = Path(root or os.getcwd()).resolve()
        self.root = str(self.root_path)
        self.blocked_patterns = tuple(
            DEFAULT_BLOCKED_PATTERNS if blocked_patterns is None else blocked_patterns
        )
        self.max_file_bytes = max_file_bytes
        super().__init__(
            name="filesystem",
            description="Read files or list directories within the assistant workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["read", "list"],
                        "description": "'read' a file or 'list' a directory",
                    },
                    "path": {
                        "type": "string",
                        "description": "File or directory path (relative to workspace root)",
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
            untrusted_output=True,
        )

    def _is_blocked(self, target: Path) -> bool:
        try:
            rel_parts = target.relative_to(self.root_path).parts
        except ValueError:
            return True
        for part in rel_parts:
            lower = part.lower()
            for pattern in self.blocked_patterns:
                if fnmatch.fnmatch(lower, pattern.lower()):
                    return True
        return False

    def _safe_path(self, path: str | None) -> Path:
        if not path:
            return self.root_path
        target = (self.root_path / path).resolve()
        if not target.is_relative_to(self.root_path):
            raise ValueError("Path escapes the workspace root")
        if target != self.root_path and self._is_blocked(target):
            raise ValueError("Access to sensitive or blocked path is denied")
        return target

    def run(self, **kwargs: Any) -> ToolResult:
        action = kwargs.get("action")
        path = kwargs.get("path")
        try:
            target = self._safe_path(path)
            if action == "list":
                if not target.is_dir():
                    return ToolResult(ok=False, error="Not a directory")
                entries = sorted(
                    entry.name
                    for entry in target.iterdir()
                    if not self._is_blocked(entry.resolve())
                    if entry.resolve().is_relative_to(self.root_path)
                )
                return ToolResult(
                    ok=True,
                    output="\n".join(entries) if entries else "(empty)",
                    data=entries,
                )
            if action == "read":
                if not target.is_file():
                    return ToolResult(ok=False, error="Not a file")
                with open(target, "rb") as fh:
                    raw = fh.read(self.max_file_bytes + 1)
                truncated = len(raw) > self.max_file_bytes
                if truncated:
                    raw = raw[: self.max_file_bytes]
                content = raw.decode("utf-8", errors="replace")
                if truncated:
                    content += (
                        f"\n... [truncated at {self.max_file_bytes} bytes]"
                    )
                return ToolResult(ok=True, output=content, data=content)
            return ToolResult(ok=False, error=f"Unknown action: {action}")
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=str(exc))


# Shell metacharacters/operators disallowed in command strings
_SHELL_META_RE = re.compile(r"(?:[;|`><\n\r]|&&|\|\||\$\()")

# Minimal safe environment passed to subprocesses (strips API keys & secrets)
_SAFE_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TERM",
    "TZ",
    "USER",
    "LOGNAME",
)


class SystemCommandTool(Tool):
    """Run an allow-listed system command safely without shell=True."""

    def __init__(
        self,
        allow_list: list[str] | None = None,
        *,
        requires_confirmation: bool = False,
    ) -> None:
        self.allow_list = set(allow_list or [])
        super().__init__(
            name="run_command",
            description="Run a safe, allow-listed system command.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Command to run (must be in the allow list)",
                    }
                },
                "required": ["command"],
                "additionalProperties": False,
            },
            requires_confirmation=requires_confirmation,
        )

    @staticmethod
    def _clean_env() -> dict[str, str]:
        return {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}

    def run(self, **kwargs: Any) -> ToolResult:
        command = kwargs.get("command", "")
        if not isinstance(command, str) or not command.strip():
            return ToolResult(ok=False, error="No command provided")
        command = command.strip()

        if _SHELL_META_RE.search(command):
            return ToolResult(
                ok=False,
                error="Command contains disallowed shell operators or control characters",
            )

        try:
            argv = shlex.split(command)
        except ValueError as exc:
            return ToolResult(ok=False, error=f"Invalid command syntax: {exc}")

        if not argv:
            return ToolResult(ok=False, error="No command provided")

        head = argv[0]
        if head not in self.allow_list:
            return ToolResult(
                ok=False,
                error=f"Command '{head}' is not in the allow list",
            )

        try:
            result = subprocess.run(
                argv,
                shell=False,
                env=self._clean_env(),
                capture_output=True,
                text=True,
                timeout=15,
            )
            output = result.stdout
            if result.stderr:
                output += "\nSTDERR: " + result.stderr
            return ToolResult(
                ok=(result.returncode == 0),
                output=output or f"(exit code {result.returncode})",
                data={"returncode": result.returncode},
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=f"Command failed: {exc}")
