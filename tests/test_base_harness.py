"""Unit tests for harness.base (BaseHarness) and harness.context."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from harness.base import BaseHarness
from harness.context import discover_context
from harness.llm import MockModel
from harness.tools import ToolRegistry, create_default_registry
from harness.types import EventType, HarnessState, LLMResponse, Message, Role, ToolCall


def test_discover_context_from_git_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sub = repo / "pkg" / "sub"
    sub.mkdir(parents=True)
    (repo / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("OUTSIDE_REPO", encoding="utf-8")
    (repo / "AGENTS.md").write_text("ROOT_RULES", encoding="utf-8")
    (sub / "AGENTS.md").write_text("SUB_RULES", encoding="utf-8")

    ctx = discover_context(sub)
    assert "OUTSIDE_REPO" not in ctx
    assert "ROOT_RULES" in ctx
    assert "SUB_RULES" in ctx
    assert ctx.index("ROOT_RULES") < ctx.index("SUB_RULES")
    assert '<ctx path="' in ctx


async def test_base_harness_tool_loop_and_stream(tmp_path: Path) -> None:
    model = MockModel(
        [
            LLMResponse(
                content="Writing file...",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "out.txt", "content": "hello world"},
                    )
                ],
                input_tokens=10,
                output_tokens=5,
            ),
            LLMResponse(
                content="All done.",
                input_tokens=20,
                output_tokens=4,
            ),
        ]
    )
    harness = BaseHarness(model=model, cwd=tmp_path)
    events = [ev async for ev in harness.run_stream("Create out.txt")]

    types = [e.type for e in events]
    assert types == [
        EventType.TURN_START,
        EventType.TEXT_DELTA,
        EventType.TOOL_START,
        EventType.TOOL_END,
        EventType.TURN_START,
        EventType.TEXT_DELTA,
        EventType.DONE,
    ]
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "hello world"
    assert harness.state.turn_count == 2
    assert harness.state.total_tokens == 39
    assert len(harness.state.tool_history) == 1


async def test_parallel_readonly_vs_sequential_write(tmp_path: Path) -> None:
    class DelayArgs(BaseModel):
        label: str

    reg = ToolRegistry()
    active = 0
    max_concurrent = 0
    order: list[str] = []

    async def ro_tool(label: str) -> str:
        nonlocal active, max_concurrent
        active += 1
        max_concurrent = max(max_concurrent, active)
        order.append(f"start:{label}")
        await asyncio.sleep(0.05)
        order.append(f"end:{label}")
        active -= 1
        return f"ro:{label}"

    async def rw_tool(label: str) -> str:
        nonlocal active, max_concurrent
        active += 1
        max_concurrent = max(max_concurrent, active)
        order.append(f"start:{label}")
        await asyncio.sleep(0.02)
        order.append(f"end:{label}")
        active -= 1
        return f"rw:{label}"

    reg.register("ro", "read-only", DelayArgs, ro_tool, is_read_only=True)
    reg.register("rw", "mutating", DelayArgs, rw_tool, is_read_only=False)

    model = MockModel(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="1", name="ro", arguments={"label": "a"}),
                    ToolCall(id="2", name="ro", arguments={"label": "b"}),
                    ToolCall(id="3", name="rw", arguments={"label": "w1"}),
                    ToolCall(id="4", name="rw", arguments={"label": "w2"}),
                ]
            ),
            LLMResponse(content="finished"),
        ]
    )
    harness = BaseHarness(model=model, tools=reg, cwd=tmp_path)
    final_text, _ = await harness.run("test batching")

    assert final_text == "finished"
    assert max_concurrent == 2
    # Both read-only calls started before either finished; mutating calls ran strictly sequentially
    assert order.index("start:a") < order.index("end:a")
    assert order.index("start:b") < order.index("end:a")
    assert order.index("end:w1") < order.index("start:w2")


async def test_on_tool_error_hook(tmp_path: Path) -> None:
    model = MockModel(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="e1",
                        name="search_replace",
                        arguments={"path": "nope.txt", "search": "a", "replace": "b"},
                    )
                ]
            ),
            LLMResponse(content="Handled error."),
        ]
    )
    harness = BaseHarness(model=model, cwd=tmp_path)
    final_text, state = await harness.run("trigger error")

    assert final_text == "Handled error."
    assert len(state.errors) == 1
    assert "search_replace" in state.errors[0]
    # Verify error message was fed back to the model in turn 2
    second_call_messages = model.calls[1][0]
    tool_msgs = [m for m in second_call_messages if m.role == Role.TOOL]
    assert len(tool_msgs) == 1
    assert "failed" in tool_msgs[0].content


async def test_subclass_super_verify_before_finish_and_retry_cap(tmp_path: Path) -> None:
    class StrictHarness(BaseHarness):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.verify_calls = 0
            self.manage_calls = 0

        def build_system_prompt(self, state: HarnessState) -> str:
            return super().build_system_prompt(state) + "\nEXTRA_RULE"

        def manage_context(self, messages: list[Message], state: HarnessState) -> list[Message]:
            self.manage_calls += 1
            return super().manage_context(messages, state)

        def verify_before_finish(
            self,
            messages: list[Message],
            state: HarnessState,
        ) -> str | None:
            self.verify_calls += 1
            base_result = super().verify_before_finish(messages, state)
            assert base_result is None
            # Always request verification to test the max-2-retries guard
            return "Please double-check tests before finishing."

    model = MockModel(
        [
            LLMResponse(content="Attempt 1"),
            LLMResponse(content="Attempt 2"),
            LLMResponse(content="Attempt 3"),
            LLMResponse(content="Should not reach"),
        ]
    )
    harness = StrictHarness(model=model, tools=create_default_registry(tmp_path), cwd=tmp_path)
    final_text, state = await harness.run("do task")

    # Initial attempt + 2 verification retries = 3 turns total; stops on 3rd without infinite loop
    assert state.turn_count == 3
    assert harness.verify_calls == 2
    assert harness.manage_calls == 3
    assert final_text == "Attempt 3"
    system_msg = model.calls[0][0][0]
    assert "EXTRA_RULE" in system_msg.content
