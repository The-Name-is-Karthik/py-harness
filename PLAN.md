# PLAN.md — `py-harness` Master Technical Specification

## Project Overview
`py-harness` is a two-layer applied AI engineering system in Python:
- **Layer 1 (`harness/` + `cli/`):** A production-grade, framework-free coding agent runtime with an async middleware loop, deterministic file/shell tools, threshold compaction, policy-as-code safety, progressive `SKILL.md` loading, and a FastAPI SSE server.
- **Layer 2 (`evolution/`):** A miniature Object-Oriented Harness (OO-HARNESS) optimizer that clusters failed agent trajectories on local training tasks, evolves specialized Python subclasses via inheritance (`super()`), and routes held-out test tasks using frozen routing lessons.

## Target Repository Structure
```text
py-harness/
├── AGENTS.md
├── PLAN.md
├── pyproject.toml
├── .env.example
├── harness/
│   ├── __init__.py
│   ├── types.py              # Pydantic models: Message, ToolCall, LLMResponse, Event, State
│   ├── llm.py                # Model(Protocol), GeminiModel, OpenAI/Anthropic adapters, MockModel
│   ├── tools.py              # ToolRegistry + bash, read_file, write_file, search_replace, grep, glob
│   ├── context.py            # Hierarchical AGENTS.md discovery + prompt assembly
│   ├── compaction.py         # Token estimation + threshold summarization + reactive overflow handling
│   ├── middleware.py         # Middleware protocol + TurnLimit, CostCap, StuckDetector, AutoCompact
│   ├── safety.py             # PLAN/DEFAULT/YOLO modes + unbypassable hardcoded deny floor
│   ├── skills.py             # Lazy-loaded .agents/skills/*/SKILL.md registry + load_skill tool
│   ├── base.py               # BaseHarness class with async loop + overridable OOP hooks
│   ├── storage.py            # SQLite (sessions.db) + JSONL trajectory persistence
│   └── server.py             # FastAPI HTTP + SSE streaming server + approval endpoint
├── cli/
│   └── main.py               # Typer + Rich thin client consuming FastAPI SSE endpoints
├── evolution/
│   ├── __init__.py
│   ├── tasks/
│   │   ├── train/            # 10 deterministic local coding/file/data tasks + pytest graders
│   │   └── test/             # 10 disjoint held-out tasks + pytest graders
│   ├── grader.py             # Isolated temp-dir task runner + deterministic pytest scoring
│   ├── cluster.py            # Failure-mode clustering over BaseHarness training trajectories
│   ├── evolver.py            # Evolution agent: proposes BaseHarness subclasses, AST-validates, tests on cluster
│   ├── router.py             # Frozen test-time router (supports task_only and task_plus_trajectory modes)
│   ├── report.py             # Runs held-out evaluation and prints Markdown benchmark comparison table
│   └── evolved_harnesses/    # Auto-generated Python subclasses + frozen lessons/catalogue JSON
└── tests/
    ├── test_tools.py
    ├── test_base_harness.py
    ├── test_middleware_safety.py
    ├── test_server.py
    └── test_evolution.py