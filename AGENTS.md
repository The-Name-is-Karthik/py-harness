# AGENTS.md — Engineering Rules for `py-harness`

## Non-Negotiable Constraints
1. **Zero Agent Frameworks:** NEVER install or import LangChain, LangGraph, CrewAI, AutoGen, LlamaIndex, PydanticAI, Haystack, or Semantic Kernel. Build the loop, tool registry, and memory layer directly in Python 3.11+ using `asyncio`, `pydantic`, and raw provider SDKs (`google-genai`, `anthropic`, or `openai`).
2. **Zero Code RAG:** NEVER add vector databases, embeddings, or semantic search for code retrieval. Use deterministic tools (`bash`, `read_file`, `write_file`, `search_replace`, `glob_files`, `grep_files`).
3. **OOP Inheritance Interface:** `BaseHarness` MUST expose clean, overridable hooks (`build_system_prompt`, `manage_context`, `on_tool_error`, `verify_before_finish`) so evolved subclasses can compose behavior via `super()`.
4. **Strict Typing & Modularity:** Python 3.11+ type hints everywhere. Keep modules cohesive and under ~300 lines where practical. Use `Protocol` for the LLM provider abstraction.
5. **Deterministic Testing:** Every module must ship with `pytest` unit tests using a mocked `Model` implementation. Unit tests must NEVER make real network/API calls.

## Execution Rules for IDE Agent
- Read `PLAN.md` before writing code.
- Implement **ONLY** the single phase requested in the user's prompt. Do not scaffold future phases early.
- After implementing a phase, run `pytest` and fix all failures before reporting completion.
- At the end of each phase, summarize: (1) files created/modified, (2) key design decisions, and (3) exact commands to run and verify.