"""Runs the memory evals in `evals/memory_cases.yaml` (offline, deterministic)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import yaml

from assistant.facts import FactExtractor
from assistant.memory import Memory
from assistant.retrieval import MemoryRetriever
from assistant.semantic import reconcile_facts
from config.settings import BASE_DIR


def run_memory_cases(path: str | Path | None = None) -> list[dict[str, Any]]:
    cases_path = Path(path) if path else BASE_DIR / "evals" / "memory_cases.yaml"
    spec = yaml.safe_load(cases_path.read_text(encoding="utf-8")) or {}
    results: list[dict[str, Any]] = []
    for case in spec.get("cases", []):
        cid = case["id"]
        kind = case["kind"]
        with tempfile.TemporaryDirectory() as tmp:
            mem = Memory(Path(tmp) / "mem.db")
            try:
                if kind == "recall":
                    sid = f"eval_{cid}"
                    for i, text in enumerate(case["messages"]):
                        mem.add_message(sid, "user" if i % 2 == 0 else "assistant", text)
                    retriever = MemoryRetriever(mem, k=int(case.get("k", 3)))
                    snippets = retriever.recall(case["query"])
                    top = [s["content"] for s in snippets[: int(case.get("k", 3))]]
                    passed = any(case["expect"] in s for s in top)
                    detail = " | ".join(top)[:200]
                elif kind == "contradiction":
                    extractor = FactExtractor(mem, mode="rules")
                    for turn in case["turns"]:
                        extractor(turn)
                    value = mem.get_fact(case["key"])
                    passed = value == case["expect_value"]
                    detail = f"{case['key']}={value}"
                elif kind == "forget":
                    for k, v in case.get("facts", {}).items():
                        mem.set_fact(k, v)
                    reconcile_facts(mem, case.get("actions", []))
                    absent = case["absent_key"]
                    ctx = mem.get_context("eval_forget")
                    passed = mem.get_fact(absent) is None and not any(
                        absent + ":" in m["content"] for m in ctx
                    )
                    detail = f"facts={sorted(mem.get_all_facts())}"
                else:
                    passed, detail = False, f"unknown kind {kind}"
            finally:
                mem.close()
        results.append(
            {
                "id": cid,
                "category": f"memory_{kind}",
                "passed": bool(passed),
                "detail": detail[:200],
            }
        )
    return results
