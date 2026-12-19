# Security Policy

## Reporting a vulnerability

Please **do not** open a public issue for a security problem.

Use GitHub's **private vulnerability reporting**: open the repository's
**Security** tab and choose **Report a vulnerability**. This keeps the report
visible only to the maintainers until a fix is ready. (If that option is not
visible, the repository owner has not enabled it yet; in that case, ask for a
private contact channel by opening a minimal issue that says only
"please enable a private security contact", with no details of the problem.)

Please include:

- the version or commit you tested,
- steps to reproduce, and what you expected versus what happened,
- the impact you believe it has.

We aim to acknowledge reports promptly, to keep you informed while we
investigate, and to credit you in the fix unless you ask us not to.

## What this project guarantees

These are the properties the code is designed to uphold. The test suite in
`tests/` exercises them; run `pytest -q` to check.

- **No API key logging.** The project does not log or print API key values.
  `python main.py --doctor` reports only the *names* of the environment
  variables that are set, never their values.
- **Sandboxed filesystem.** The `filesystem` tool resolves paths with
  `Path.resolve()` and refuses anything outside the workspace root, including
  via symlinks. Sensitive files (`.env*`, `.git`, `*.pem`, `*.key`, `id_rsa*`,
  `credentials*`) are denied, and reads are capped at `tools.max_file_bytes`.
- **Allow-listed commands.** `run_command` runs only command heads listed in
  `tools.command_allow_list`, with `shell=False`, and rejects shell
  metacharacters. API keys are scrubbed from the subprocess environment.
- **Human-in-the-loop for risky tools.** Tools marked `requires_confirmation`
  are gated by a confirmation callback before they run. Setting
  `tools.confirm_commands: true` or passing `--confirm-tools` makes shell
  commands prompt for `[y/N]` approval.
- **Untrusted output is delimited.** Output from web search, files, and plugins
  marked `untrusted_output` is wrapped in `<untrusted_tool_output>` tags before
  it reaches the model.

## What this project does not protect against

- **Plugins are trusted code.** Every `plugins/*.py` file is imported and run
  with your full user privileges at startup. Only install plugins you have read.
- **Configured MCP servers are trusted.** An MCP server runs with your
  privileges and receives whatever arguments the model sends to its tools.
- **Your chosen cloud provider sees your prompts.** See the "What leaves your
  computer" table in the README. The `mock` and local `ollama` setups keep
  prompts on your machine.
- **Secrets in `config.yaml` are your responsibility.** Put keys in `.env`
  (gitignored), not in committed YAML.

## Supported versions

Security fixes are applied to the latest commit on the default branch.
