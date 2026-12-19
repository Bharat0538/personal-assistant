# Offline benchmarks

Regenerate with `python -m evals.bench --write docs/BENCHMARKS.md`.

Machine: Darwin arm64, Python 3.14.7

| Scenario | n | p50 (ms) | p95 (ms) | model calls |
|---|---:|---:|---:|---:|
| instant: time | 200 | 0.229 | 0.566 | 0 |
| instant: math | 200 | 0.244 | 0.326 | 0 |
| llm: free-form chat (scripted) | 200 | 0.251 | 0.33 | 200 |
