# Contributing

Thanks for helping make this assistant better. This project is local-first and
security-minded, so changes are kept small and every behaviour change comes with
a test.

## Setup

Requires Python 3.11 or newer.

```bash
git clone <your fork or this repo>
cd personal-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # optional: the default `mock` provider needs no key
python main.py --doctor     # check Python, provider key names, DB, FTS5, plugins
```

`--doctor` only reports the *names* of environment variables that are set. It
never prints values, so it is safe to paste its output into an issue.

## Tests and evals

Run these before you open a pull request. CI runs the same commands on Python
3.11 and 3.13.

```bash
pytest -q                     # unit and security tests (no network, no API key)
python -m evals.run_evals     # behavioural and security evals (JSON report)
```

Tests use the offline `mock` provider and temporary SQLite databases. Do not
add tests that call a real provider or a live network service.

## One small test per bug

When you fix a bug, add a small regression test that fails before the fix and
passes after it. Name it after the behaviour it protects, for example
`test_run_command_rejects_pipes`. Keep one bug per test so that a future failure
points straight at the incident.

## Ground rules

- **Keep changes minimal.** Do not refactor unrelated code in the same change.
- **Do not weaken security controls.** Changes to the filesystem sandbox,
  command allow-list, confirmation gates, or key handling need a clear reason
  and a test that proves the protection still holds.
- **Never commit secrets.** `.env`, keys, and tokens stay out of git. Do not put
  personal absolute paths in committed config; use `config.example.yaml` as the
  shareable template.
- **Do not print or log API key values.**

## Pull requests

- Describe what changed and why, and list the commands you ran and their result.
- Keep one logical change per pull request.
- Report security issues privately, as described in [SECURITY.md](SECURITY.md).
