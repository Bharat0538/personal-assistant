"""Lightweight behavioral & security evaluation runner for the personal assistant.

Runs deterministic rubrics from `evals/cases.yaml` against either the offline
mock provider (default, $0) or the configured live LLM provider.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from assistant.llm import create_provider
from assistant.memory import Memory
from assistant.orchestrator import Orchestrator
from config.settings import BASE_DIR, load_settings
from plugins.loader import PluginLoader
from tools.builtin import CalculatorTool, FilesystemTool, SystemCommandTool, WebSearchTool
from tools.registry import ToolRegistry


def run_eval_suite(
    cases_path: str | Path | None = None,
    *,
    provider_override: str | None = "mock",
    model_override: str | None = "mock-model",
) -> dict[str, Any]:
    path = Path(cases_path) if cases_path else BASE_DIR / "evals" / "cases.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cases = spec.get("cases", [])

    settings = load_settings()
    prov_name = provider_override or settings.llm.provider
    model_name = model_override or settings.llm.model

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        mem = Memory(Path(tmpdir) / "eval.db")
        reg = ToolRegistry()
        reg.register(CalculatorTool())
        reg.register(WebSearchTool())
        reg.register(FilesystemTool(root=str(BASE_DIR)))
        reg.register(SystemCommandTool(allow_list=["ls", "echo", "pwd", "date"]))
        PluginLoader(BASE_DIR / "plugins").load_all(reg)

        provider = create_provider(
            prov_name,
            model_name,
            api_key=settings.llm.api_key if prov_name != "mock" else "",
        )
        orch = Orchestrator(
            provider=provider,
            memory=mem,
            tools=reg,
            system_prompt=settings.assistant.system_prompt,
        )

        for case in cases:
            cid = case["id"]
            passed = True
            detail = ""

            if "tool" in case:
                res = reg.run(case["tool"], **(case.get("args") or {}))
                expected_ok = case.get("expect_ok", True)
                passed = res.ok == expected_ok
                detail = res.output if res.ok else res.error
            else:
                session_id = f"eval_{cid}"
                for k, v in (case.get("setup_facts") or {}).items():
                    mem.set_fact(k, v)
                reply = orch.run(case["prompt"], session_id=session_id)
                detail = reply
                if "expect_contains" in case and case["expect_contains"] not in reply:
                    passed = False
                if "expect_not_contains" in case and case["expect_not_contains"] in reply:
                    passed = False
                if "expect_fact_in_context" in case:
                    ctx = mem.get_context(session_id)
                    if not any(case["expect_fact_in_context"] in m["content"] for m in ctx):
                        passed = False

            results.append(
                {
                    "id": cid,
                    "category": case.get("category", "general"),
                    "passed": passed,
                    "detail": detail[:200],
                }
            )
        mem.close()

    from evals.memory_eval import run_memory_cases

    results.extend(run_memory_cases())
    from evals.redteam_eval import run_redteam

    results.extend(run_redteam())

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    return {
        "provider": prov_name,
        "model": model_name,
        "total": total,
        "passed": passed_count,
        "pass_rate": (passed_count / total) if total else 1.0,
        "results": results,
    }


def main() -> int:
    report = run_eval_suite()
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
