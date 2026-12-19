"""Offline latency benchmark: `python -m evals.bench [--write docs/BENCHMARKS.md]`.

Compares the instant path (no model call) with a full LLM turn through
`ScriptedProvider`, so no network or API key is needed. Timings are wall-clock
on the machine that runs it; the provider's own latency is excluded by design.
"""

from __future__ import annotations

import argparse
import platform
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from assistant.clocks import LatencyRecorder
from assistant.fake_provider import ScriptedProvider
from assistant.instant import match_instant
from assistant.memory import Memory
from assistant.orchestrator import Orchestrator
from tools.builtin import CalculatorTool
from tools.registry import ToolRegistry

FIXED_NOW = datetime(2026, 12, 19, 10, 30).astimezone()

SCENARIOS = [
    ("instant: time", "what time is it"),
    ("instant: math", "what is 25 + 17 * 2"),
    ("llm: free-form chat (scripted)", "write me a haiku about rain"),
]


def run_bench(n: int = 200) -> dict:
    rec = LatencyRecorder()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        mem = Memory(Path(tmp) / "bench.db")
        reg = ToolRegistry()
        reg.register(CalculatorTool())
        provider = ScriptedProvider(["A quiet haiku."] * (n * len(SCENARIOS)))
        orch = Orchestrator(
            provider=provider,
            memory=mem,
            tools=reg,
            system_prompt="bench",
            summarize_threshold=0,
            instant_router=lambda text, now: match_instant(text, now),
            latency=rec,
            now_fn=lambda: FIXED_NOW,
        )
        for label, prompt in SCENARIOS:
            calls_before = len(provider.calls)
            samples = []
            for i in range(n):
                t0 = time.perf_counter()
                orch.run(prompt, session_id=f"bench_{label}_{i}")
                samples.append(time.perf_counter() - t0)
            samples.sort()
            p50 = samples[max(0, int(round(0.5 * n)) - 1)] * 1000
            p95 = samples[max(0, int(round(0.95 * n)) - 1)] * 1000
            rows.append(
                {
                    "scenario": label,
                    "n": n,
                    "p50_ms": round(p50, 3),
                    "p95_ms": round(p95, 3),
                    "model_calls": len(provider.calls) - calls_before,
                }
            )
        mem.close()
    return {"rows": rows, "stages": rec.summary()}


def to_markdown(result: dict) -> str:
    lines = [
        "| Scenario | n | p50 (ms) | p95 (ms) | model calls |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in result["rows"]:
        lines.append(
            f"| {r['scenario']} | {r['n']} | {r['p50_ms']} | {r['p95_ms']} | {r['model_calls']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline latency bench")
    parser.add_argument("-n", type=int, default=200)
    parser.add_argument("--write", default=None, help="Write the markdown table to this file")
    args = parser.parse_args(argv)
    result = run_bench(args.n)
    table = to_markdown(result)
    header = f"Machine: {platform.system()} {platform.machine()}, Python {platform.python_version()}\n\n"
    print(header + table)
    if args.write:
        Path(args.write).write_text(
            "# Offline benchmarks\n\nRegenerate with `python -m evals.bench --write docs/BENCHMARKS.md`.\n\n"
            + header + table + "\n",
            encoding="utf-8",
        )
    p50_instant = result["rows"][0]["p50_ms"]
    return 0 if p50_instant < 50 else 1


if __name__ == "__main__":
    sys.exit(main())
