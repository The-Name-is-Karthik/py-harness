# py-harness

A coding-agent runtime written from scratch in Python 3.11+: an overridable agent loop, deterministic file and shell tools, a permission policy, multi-turn sessions, streaming, background processes with a real-browser check, and a small evaluation harness. It uses only `asyncio`, `pydantic` and the raw provider SDKs. There are no agent frameworks and no vector databases.

It started as a study of how tools like Claude Code and OpenCode work. It is a learning project and a working one, but it is not a replacement for them (see [Limitations](#limitations)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.svg">
    <img alt="py-harness architecture: CLI and HTTP server feed the BaseHarness loop, which talks to the model, middleware and a gated tool executor" src="docs/images/architecture-light.svg" width="900">
  </picture>
</p>

<p align="center">
  <img alt="Animated walkthrough of the architecture, shown at 2x speed" src="docs/media/architecture-walkthrough.gif" width="760"><br>
  <sub>Walkthrough at 2x speed. <a href="docs/media/architecture-walkthrough.webm">Full-speed WebM (80 s)</a>.</sub>
</p>

## Contents

[Highlights](#highlights) · [Quickstart](#quickstart) · [Examples](#examples) · [Usage](#usage) · [Try it yourself](#try-it-yourself) · [Safety](#safety) · [Testing](#testing) · [Evaluation](#evaluation) · [Project layout](#project-layout) · [Limitations](#limitations)

## Highlights

| Area | What is there |
|---|---|
| **Agent loop** | Async `run_stream()` / `run()` with four overridable hooks: `build_system_prompt`, `manage_context`, `on_tool_error`, `verify_before_finish`. Subclasses compose behaviour with `super()`. Consecutive read-only tool calls run concurrently; edits run in order. |
| **Providers** | Gemini, Anthropic, OpenAI and NVIDIA NIM behind one `Model` `Protocol`, plus a deterministic `MockModel` for tests. `RetryingModel` backs off on 429/503/overload. OpenAI-compatible providers stream tokens. |
| **Tools** | `bash`, `read_file`, `write_file`, `search_replace`, `glob_files`, `grep_files`, `todo_write`. Wrong argument names are mapped (`command` becomes `cmd`) and validation errors list the expected parameters. |
| **App-building tools** | `bg_start` / `bg_logs` / `bg_stop` run dev servers in the background. `browser_check` opens a local page in headless Chromium and reports visible text, console errors and failed requests. `web_fetch` reads public docs. |
| **Safety** | `plan`, `default` and `yolo` modes, an approval flow, a regex deny floor for destructive commands, a workspace boundary, credential-path blocking and secret scrubbing for subprocess environments. Not a sandbox; see [Safety](#safety). |
| **Reliability** | Turn, cost and token limits; a stuck-loop detector keyed on call and result; stale tool-output pruning; LLM compaction with a reactive retry on context overflow; a self-check that sends back a run that edited files but never ran anything; an optional test verifier. |
| **Sessions** | Conversations persist to SQLite and resume after a restart. Runs can be cancelled. `/undo` restores the files a run edited. |
| **Workflow** | `--plan-first` blocks edits until a plan is approved. `AGENTS.md` discovery, lazily loaded `SKILL.md` skills, bounded subagents and an MCP stdio client. |
| **Interfaces** | A Typer + Rich CLI (`run`, `chat`, `serve`) and a FastAPI server that streams events over SSE. |
| **Evaluation** | 36 graded tasks (18 train, 18 held-out) with validated reference solutions, an isolated pytest grader and a baseline runner that excludes provider outages from pass rates. |

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/The-Name-is-Karthik/py-harness.git
cd py-harness
uv sync --extra dev
cp .env.example .env            # then set one provider key
export GEMINI_API_KEY="..."     # or ANTHROPIC_API_KEY, OPENAI_API_KEY, NVIDIA_API_KEY
```

Run a task in-process:

```bash
.venv/bin/py-harness run --local --provider gemini "Add a --verbose flag to cli.py"
```

Start an interactive session (`/undo` reverts the last run's edits, `/reset` clears history, `/exit` quits):

```bash
.venv/bin/py-harness chat --local --provider anthropic
```

Optional extras:

```bash
uv sync --extra browser && .venv/bin/playwright install chromium   # enables browser_check
```

Default models: `gemini-2.5-flash`, `claude-sonnet-4-20250514`, `gpt-4o`, `nvidia/nemotron-3.5-lightning-30b-a3b`. Override with `--model`.

## Examples

### A real session

The harness writes a function and its tests, runs them, and reports what changed. This is unedited output from `py-harness run` against `nvidia/nemotron-3.5-lightning-30b-a3b`. The first `bash` call failed because `python` is not on this machine's PATH, and the agent corrected itself on the next turn.

<p align="center"><img alt="Terminal recording of py-harness writing fizzbuzz.py and test_fizzbuzz.py and running pytest" src="docs/images/cli-run.svg" width="760"></p>

### An app it built, checked in a real browser

Given one prompt ("build a notes app with a JSON API and a frontend, start it with `bg_start`, verify it with `browser_check`, fix what you find"), the agent wrote `server.py`, `index.html` and `app.js`. It ran `browser_check` ten times; two of those runs reported 404s the agent then fixed. Below is the final page, screenshotted by driving it with a real Chromium: two notes added through the UI.

<p align="center"><img alt="Notes app built by the harness, showing two notes with Delete buttons" src="docs/images/app-built-by-harness.png" width="640"></p>

This is one model on one small app. It shows the tools close the loop; it is not a success rate.

## Usage

### CLI

| Command | Purpose |
|---|---|
| `py-harness run "<task>" --local` | One task, in-process. Without `--local` it talks to a running server. |
| `py-harness chat --local` | Multi-turn session in the terminal. |
| `py-harness serve --port 8000` | Start the HTTP + SSE server. |

Useful flags on `run` and `chat`: `--mode plan|default|yolo`, `--provider`, `--model`, `--cwd`, `--verify auto` (run the project's tests before the agent may finish), `--plan-first` (no edits until a plan is approved).

### Python SDK

```python
import asyncio
from harness import (
    ApprovalMode, BaseHarness, GeminiModel, HarnessState, Message,
    RetryingModel, SafetyPolicy, default_middlewares,
)

class TestsFirst(BaseHarness):
    def build_system_prompt(self, state: HarnessState) -> str:
        return super().build_system_prompt(state) + "\nAlways run pytest before finishing."

    def verify_before_finish(self, messages: list[Message], state: HarnessState) -> str | None:
        if not any(t["name"] == "bash" for t in state.tool_history):
            return "Run pytest via bash to verify your changes before finishing."
        return super().verify_before_finish(messages, state)

async def main() -> None:
    model = RetryingModel(GeminiModel("gemini-2.5-flash"))
    harness = TestsFirst(
        model=model,
        cwd=".",
        middlewares=default_middlewares(model),
        safety=SafetyPolicy(mode=ApprovalMode.DEFAULT, cwd="."),
        self_check=True,
    )
    text, state = await harness.run("Fix the bug in app.py")
    follow_up, _ = await harness.run("Now add a regression test")   # same conversation
    print(text, follow_up, state.turn_count, state.total_tokens)

asyncio.run(main())
```

Subclasses can be registered by name with `register_harness_class`, so a server session can select one through its `harness_class` field.

### HTTP API

Start the server with `py-harness serve`, then:

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/sessions` | Create a session (`cwd`, `approval_mode`, `provider`, `model_name`, `harness_class`, `plan_first`) |
| `POST` | `/sessions/{id}/run` | Run one user turn; streams events as SSE. `409` if a run is active |
| `POST` | `/sessions/{id}/approve` | Resolve a pending approval (`{"approved": true}`) |
| `POST` | `/sessions/{id}/cancel` | Cancel the active run |
| `POST` | `/sessions/{id}/undo` | Revert the files edited by the last run that changed any |
| `GET` | `/sessions/{id}` | Session metadata and ordered events |

The server has no authentication and binds to `127.0.0.1` by default. Do not expose it publicly.

### MCP

Verified against the official `@modelcontextprotocol/server-filesystem` server (16 tools discovered, `fs__read_text_file` called through the registry).

```python
from harness import MCPClient, MCPServerConfig, create_default_registry

registry = create_default_registry(".")
mcp = MCPClient.from_stdio(MCPServerConfig(
    name="fs", command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "."]))
await mcp.connect()
mcp.register_tools(registry)   # registers fs__read_file, ...
```

## Try it yourself

Set up a scratch directory and a provider key, then pick a feature:

```bash
export NVIDIA_API_KEY=...        # or GEMINI_API_KEY and use --provider gemini
mkdir /tmp/play && cd /tmp/play && printf 'def add(a, b):\n    return a + b\n' > a.py
H=/path/to/py-harness/.venv/bin/py-harness
```

| Feature | Command |
|---|---|
| Basic task | `$H run --local --mode yolo --provider nvidia "Add a test for add() and run it"` |
| Subagent | `$H run --local --mode yolo --provider nvidia "Use delegate_task (read_only) to summarize a.py"` |
| Approval prompts | `$H run --local --mode default --provider nvidia "Create notes.txt"` |
| Read-only mode | `$H run --local --mode plan --provider nvidia "Create notes.txt"` (edits are refused) |
| Plan first | `$H run --local --mode default --plan-first --provider nvidia "Build a small calculator CLI"` |
| Test verifier | `$H run --local --mode yolo --verify auto --provider nvidia "Fix the failing test"` |
| Chat and undo | `$H chat --local --mode yolo --provider nvidia`, ask for an edit, then type `/undo` |
| Skills | Add `.agents/skills/demo/SKILL.md` with `name` and `description` frontmatter and ask the agent to use it |
| Server | `$H serve` in one terminal, `$H chat --provider nvidia --mode default` in another |

To experiment with the harness itself, subclass `BaseHarness` (see the [SDK example](#python-sdk)), change a hook, and rerun the evaluation to compare pass rates.

What has been run for real, not only under test:

| Component | Status |
|---|---|
| Core loop, tools, sessions, server, undo, plan-first | Run live (NVIDIA) and unit-tested |
| Subagents (`delegate_task`) | Run live (NVIDIA) and unit-tested |
| MCP client | Run against the official filesystem server and unit-tested |
| Background processes, `browser_check` | Run against a real server and a real Chromium |
| Skills, `AGENTS.md` discovery, `--verify` | Unit-tested only |
| Gemini and Anthropic adapters | Unit-tested with mocks only; not run live |

## Safety

`SafetyPolicy` reduces accidents. It is **not a security boundary**.

- The deny floor is a list of regular expressions over the `bash` command (recursive `rm` of `/` or `~`, `mkfs`, `dd of=/dev/`, fork bombs, `curl | sh`, obvious credential exfiltration). Regexes cannot catch everything; `sh -c`, `python -c` and encodings get around them. It applies in every mode, including `yolo`.
- `default` mode asks before every mutating tool. `yolo` runs them without asking, so `bash` can do anything the OS user can.
- File tools ask before touching paths outside the workspace; credential paths (`~/.ssh`, `id_rsa`, `.aws/credentials`, ...) are always refused.
- Subprocesses do not inherit environment variables that look like secrets (`*API_KEY*`, `*TOKEN*`, `*SECRET*`, ...), but a command can still read files the user can read.
- `web_fetch` refuses private and loopback addresses and needs approval in `default` mode. `browser_check` only opens `localhost` pages.
- For untrusted tasks or models, run the harness in a container or VM.

## Testing

The suite has 159 deterministic tests. They use a mock model and never touch the network; a few start local subprocesses or a local server.

```bash
.venv/bin/pytest -q
.venv/bin/ruff check harness cli tests evolution
```

One test drives a real Chromium against a local page; it is skipped automatically when Chromium is not installed.

Run the evaluation tasks against a real model (costs API tokens):

```bash
export NVIDIA_API_KEY=...       # or GEMINI_API_KEY with --provider gemini
.venv/bin/python -m evolution.baseline --provider nvidia --split test --prefix hard_ \
    --repeats 3 --max-turns 25 --out baseline_hard_test.json
```

## Evaluation

The `evolution/` package holds 36 tasks (18 train, 18 held-out, easy and hard). Each task is a directory with a prompt, setup files, a reference solution and a pytest grader. A test checks that every task fails when unsolved and passes with its reference solution. The baseline runner executes the harness in `yolo` mode inside a throwaway temp workspace and excludes provider crashes (quota, overload) from pass rates.

Results on the 8 hard held-out tasks, 3 runs each (24 runs), with `nvidia/nemotron-3.5-lightning-30b-a3b` on NVIDIA's free tier and a 25-turn limit:

| Configuration | Pass rate | Notes |
|---|---|---|
| After prompt, stuck-detector and malformed-JSON fixes | **58%** (14/24) | about 4M tokens |
| Current defaults (self-check, pruning, extra tools, longer prompt) | **50%** (12/24) | about 5.2M tokens; average turns rose, two tasks now average the full 25 |

Per-task results (earlier configuration / current): `fix_ttlcache` 3/3 and 2/3, `token_bucket` 3/3 and 3/3, `log_summary` 2/3 and 3/3, `csv_parser` 2/3 and 0/3, `event_bus` 2/3 and 1/3, `matrix_ops` 1/3 and 2/3, `bank_account` 1/3 and 1/3, `semver` 0/3 and 0/3.

How to read this:

- Treat both rows as a small-sample baseline for a small free-tier model. At n = 24 the two-run gap is within noise, so the current defaults are not shown to be better or worse.
- The current configuration changed several things at once, so nothing here isolates which one cost turns. A one-factor-at-a-time rerun (`--max-turns 40`, `--no-self-check`) is the obvious next step.
- A first single run scored 3/8; three of its five failures passed on a plain rerun. One run per task is not enough to draw conclusions.
- Failure analysis of that first run led to real fixes: the stuck detector halted legitimate fix-and-retest loops, malformed tool-call JSON crashed a run, and the system prompt was a single sentence.

Results from earlier versions of this README (HumanEval, Terminal-Bench, mock-model micro-benchmarks) are not reproducible from this repository and have been removed.

## Project layout

```text
py-harness/
├── harness/
│   ├── base.py          # BaseHarness loop, four hooks, multi-turn history, self-check
│   ├── executor.py      # tool phase: safety checks, parallel reads, serial edits, middleware
│   ├── prompt.py        # system prompt: environment facts and working-method guide
│   ├── llm.py           # Model Protocol, MockModel, provider factory
│   ├── providers/       # Gemini, Anthropic, OpenAI-compatible (also NVIDIA NIM)
│   ├── retry.py         # RetryingModel
│   ├── registry.py      # ToolRegistry: validation, argument aliases, truncation
│   ├── tools.py         # bash, read/write, search_replace, glob, grep
│   ├── process.py       # background processes and bg_* tools
│   ├── browser.py       # browser_check (Playwright, optional)
│   ├── webfetch.py      # web_fetch
│   ├── todo.py          # todo_write
│   ├── plan.py          # plan-first gate and submit_plan
│   ├── checkpoint.py    # file snapshots for undo
│   ├── middleware.py    # turn, cost, token limits; stuck detector; auto-compaction
│   ├── pruning.py       # shrinks stale tool output
│   ├── compaction.py    # token estimation and pair-preserving compaction
│   ├── safety.py        # modes, deny floor, workspace and credential checks
│   ├── context.py       # hierarchical AGENTS.md discovery
│   ├── skills.py        # lazily loaded SKILL.md registry
│   ├── subagent.py      # bounded delegate_task
│   ├── mcp.py           # stdio JSON-RPC 2.0 client
│   ├── verify.py        # VerifiedHarness
│   ├── variants.py      # name to harness-class registry
│   ├── storage.py       # SQLite sessions, events, conversations
│   └── server.py        # FastAPI HTTP + SSE server
├── cli/main.py          # Typer + Rich CLI
├── evolution/           # graded tasks, grader, baseline runner
├── tests/               # deterministic pytest suite
└── docs/images/         # architecture diagrams and screenshots
```

The architecture diagram was generated with [Archify](https://github.com/tt-a1i/archify) from the source at commit `2f3faa3`, with 25 source references verified.

## Limitations

- **Not a sandbox.** See [Safety](#safety).
- **Small-model results only.** All measurements use one free-tier model; nothing here is evidence about frontier models.
- **Streaming** works for OpenAI-compatible providers only; Gemini and Anthropic return whole responses.
- **Undo is in memory** and covers `write_file` and `search_replace`, not edits made through `bash`.
- **`browser_check` is text-only** (plus an optional screenshot file); it cannot judge visual design.
- **No authentication** on the server, no parallel subagents, no MCP config file or reconnect.
- **`base.py` is about 400 lines**, over the 300-line guideline in `AGENTS.md`.
- **Layer 2 is not built.** `PLAN.md` describes an optimizer that clusters failures and evolves harness subclasses (`cluster.py`, `evolver.py`, `router.py`, `report.py`). Only its inputs exist: the task sets, the grader and the baseline runner.
