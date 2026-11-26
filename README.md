# `py-harness`

> A framework-free, async Python 3.11+ coding-agent runtime with overridable OOP hooks, deterministic local tools, policy-as-code safety, subagent delegation, MCP stdio support, and a FastAPI SSE control plane.

No LangChain, no LangGraph, no CrewAI, no vector/RAG databases—just `asyncio`, `pydantic`, raw provider SDKs (`google-genai`, `anthropic`, `openai`), and deterministic file/shell tools.

---

## Key Capabilities

- **Overridable OOP Runtime (`BaseHarness`):** Async `run_stream()` / `run()` loop with 4 composable hooks (`build_system_prompt`, `manage_context`, `on_tool_error`, `verify_before_finish`) and automatic `asyncio.gather` batching for consecutive read-only tool calls while serializing mutations.
- **Provider-Agnostic `Model` `Protocol`:** First-class async adapters for **Google Gemini** (`GeminiModel`), **Anthropic Claude** (`AnthropicModel`), **OpenAI** (`OpenAIModel`), plus a deterministic `MockModel` for zero-network testing.
- **Deterministic Tool Runtime (`ToolRegistry`):** Pydantic-validated schemas for `bash` (process-group `SIGKILL` timeout + 25k-char truncation), `read_file`, `write_file`, `search_replace` (unique-match guard), `glob_files`, and `grep_files` (`rg` with Python fallback).
- **Middleware Pipeline:** Composable `before_turn` / `after_tool` safeguards—`TurnLimitMiddleware`, `CostCapMiddleware`, `StuckDetectorMiddleware` (SHA-256 over tool name + sorted JSON args), and `AutoCompactMiddleware`.
- **Two-Layer Context Compaction:** Proactive threshold compaction + reactive overflow retry that preserves `SYSTEM` prompts and never orphans `TOOL`–`ASSISTANT` call/result pairs.
- **Policy-as-Code Safety (`SafetyPolicy`):** `plan` (read-only), `default` (interactive approval), and `yolo` (auto-approve) modes, workspace-boundary checks, and an unbypassable 7-pattern regex deny floor enforced even in `yolo` mode.
- **Context & Progressive Skills:** Hierarchical `AGENTS.md` discovery from git root to `cwd`, plus lazy-loaded `.agents/skills/*/SKILL.md` via `load_skill`.
- **Subagent Delegation & MCP Client:** Bounded child `BaseHarness` spawning (`delegate_task` with `read_only` mode and recursion depth cap) and a stdio JSON-RPC 2.0 `MCPClient` that registers external MCP tools into `ToolRegistry`.
- **FastAPI SSE Server & SQLite/JSONL Persistence:** Streaming `EventType` endpoints with an async `asyncio.Event` `/approve` handshake and `SessionStore` trajectory export.

---

## Architecture

```text
Typer + Rich CLI (cli/main.py)
   │  (--local in-process or HTTP + SSE)
   ▼
FastAPI SSE Server (harness/server.py) ──► SQLite + JSONL Store (harness/storage.py)
   │  (async /approve handshake)
   ▼
BaseHarness (harness/base.py)
   ├── Hooks: build_system_prompt, manage_context, on_tool_error, verify_before_finish
   ├── Middleware: TurnLimit, CostCap, StuckDetector (SHA-256), AutoCompact
   ├── SafetyPolicy: plan / default / yolo + 7-pattern hardcoded deny floor
   ├── Context & Skills: hierarchical AGENTS.md + lazy SKILL.md (load_skill)
   ├── Tools: bash, read_file, write_file, search_replace, glob_files, grep_files
   ├── Subagents & MCP: delegate_task + StdioMCPTransport JSON-RPC 2.0 client
   └── Model Protocol: GeminiModel | AnthropicModel | OpenAIModel | MockModel
```

---

## Quickstart

### 1. Install & Configure

```bash
uv sync --extra dev
cp .env.example .env
```

Export whichever provider key you want to use:

```bash
export GEMINI_API_KEY="your-gemini-key"       # default: gemini-2.5-flash
export ANTHROPIC_API_KEY="your-anthropic-key" # default: claude-sonnet-4-20250514
export OPENAI_API_KEY="your-openai-key"       # default: gpt-4o
```

### 2. Run Deterministic Tests & Linter

```bash
.venv/bin/pytest -v
.venv/bin/ruff check harness cli tests
```

### 3. CLI Usage (All Providers)

```bash
# In-process (--local) with Gemini, Anthropic, or OpenAI
.venv/bin/py-harness run --local --provider gemini "Inspect this repo and summarize it"
.venv/bin/py-harness run --local --provider anthropic --model claude-sonnet-4-20250514 "Fix failing tests"
.venv/bin/py-harness run --local --provider openai --model gpt-4o --mode plan "Review harness/base.py"

# Client-server SSE mode
.venv/bin/py-harness serve --port 8000
.venv/bin/py-harness run --provider gemini --mode default "Add unit tests for utils.py"
```

---

## Python SDK & OOP Subclassing

```python
import asyncio
from harness import BaseHarness, GeminiModel, ApprovalMode, SafetyPolicy, HarnessState, Message

class VerifiedHarness(BaseHarness):
    def build_system_prompt(self, state: HarnessState) -> str:
        return super().build_system_prompt(state) + "\nAlways run pytest before finishing."

    def verify_before_finish(self, messages: list[Message], state: HarnessState) -> str | None:
        if not any(t["name"] == "bash" for t in state.tool_history):
            return "Run pytest via bash to verify your changes before finishing."
        return super().verify_before_finish(messages, state)

async def main() -> None:
    harness = VerifiedHarness(
        model=GeminiModel("gemini-2.5-flash"),
        cwd=".",
        safety=SafetyPolicy(mode=ApprovalMode.DEFAULT, cwd="."),
    )
    final_text, state = await harness.run("Fix the bug in app.py")
    print(final_text, state.turn_count, state.total_tokens)

asyncio.run(main())
```

### Connecting an MCP Stdio Server

```python
from harness import MCPClient, MCPServerConfig, create_default_registry

registry = create_default_registry(".")
mcp = MCPClient.from_stdio(MCPServerConfig(name="fs", command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "."]))
await mcp.connect()
mcp.register_tools(registry)  # registers fs__read_file, etc.
```

---

## FastAPI SSE Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/sessions` | Create a session (`cwd`, `approval_mode`, `provider`, `model_name`) |
| `POST` | `/sessions/{id}/run` | Stream `HarnessEvent`s over Server-Sent Events (`text/event-stream`) |
| `POST` | `/sessions/{id}/approve` | Resolve a pending `approval_required` tool execution (`{"approved": true}`) |
| `GET` | `/sessions/{id}` | Fetch persisted session metadata and ordered events from SQLite |

---

## Benchmarks & Verification

- **Test Suite:** `27 / 27` `pytest` tests passing (`MockModel`, zero network calls), `ruff` clean.
- **Runtime Micro-Benchmarks (`MockModel`):**
  - **5.67×** faster on batched read-only tool calls (`asyncio.gather` vs. sequential writes).
  - **69.2%** token reduction via pair-preserving context compaction.
  - **90%** turn savings on stuck-loop detection (halted at turn 5 vs. 50 max).
  - **100% (7/7)** block rate on destructive/exfiltration commands in `yolo` mode.
  - **69.7 ms** FastAPI SSE + SQLite end-to-end session round-trip.
- **Live Public Benchmark Slices (`gemini-3.1-flash-lite`):**
  - **OpenAI HumanEval (`HumanEval/0`–`5`):** `6 / 6` (**100.0% pass@1**).
  - **Terminal-Bench (`analyze-access-logs`, `assign-seats`):** `1 / 2` (**50.0%**).

---

## Repository Layout

```text
py-harness/
├── harness/
│   ├── base.py          # BaseHarness async loop + OOP hooks
│   ├── llm.py           # Model Protocol + Gemini, Anthropic, OpenAI, MockModel
│   ├── tools.py         # ToolRegistry + bash, read_file, write_file, search_replace, glob, grep
│   ├── middleware.py    # TurnLimit, CostCap, StuckDetector, AutoCompact
│   ├── safety.py        # plan/default/yolo modes + hardcoded deny floor
│   ├── compaction.py    # Token estimation + pair-preserving compaction
│   ├── context.py       # Hierarchical AGENTS.md discovery
│   ├── skills.py        # Lazy-loaded SKILL.md registry + load_skill
│   ├── subagent.py      # Bounded delegate_task subagent runner
│   ├── mcp.py           # Stdio JSON-RPC 2.0 MCPClient
│   ├── storage.py       # SQLite SessionStore + JSONL export
│   └── server.py        # FastAPI HTTP + SSE server
├── cli/
│   └── main.py          # Typer + Rich CLI
└── tests/               # 27 deterministic pytest tests
```
