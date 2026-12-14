"""Plan-first mode (no network)."""

from __future__ import annotations

from pathlib import Path

from harness.base import BaseHarness
from harness.llm import MockModel
from harness.plan import PLAN_GATE_MESSAGE
from harness.safety import ApprovalMode, SafetyPolicy
from harness.types import LLMResponse, Role, ToolCall


def _call(i: str, name: str, **args: object) -> ToolCall:
    return ToolCall(id=i, name=name, arguments=args)


async def test_edits_blocked_until_plan_submitted(tmp_path: Path) -> None:
    (tmp_path / "r.txt").write_text("readable")
    model = MockModel(
        [
            LLMResponse(
                tool_calls=[
                    _call("1", "read_file", path="r.txt"),
                    _call("2", "write_file", path="a.txt", content="early"),
                    _call("3", "bash", cmd="touch b.txt"),
                ]
            ),
            LLMResponse(tool_calls=[_call("4", "submit_plan", plan="- create a.txt")]),
            LLMResponse(tool_calls=[_call("5", "write_file", path="a.txt", content="planned")]),
            LLMResponse(content="done"),
        ]
    )
    harness = BaseHarness(
        model=model, cwd=tmp_path, plan_first=True, safety=SafetyPolicy(mode=ApprovalMode.YOLO, cwd=tmp_path)
    )
    await harness.run("build")
    first_results = [m.content for m in model.calls[1][0] if m.role == Role.TOOL]
    assert "readable" in first_results[0]
    assert PLAN_GATE_MESSAGE in first_results[1] and PLAN_GATE_MESSAGE in first_results[2]
    assert not (tmp_path / "b.txt").exists()
    assert (tmp_path / "a.txt").read_text() == "planned"  # allowed after the plan


async def test_rejected_plan_keeps_edits_blocked(tmp_path: Path) -> None:
    async def deny(tool: str, args: dict, reason: str) -> bool:
        return tool != "submit_plan"

    model = MockModel(
        [
            LLMResponse(tool_calls=[_call("1", "submit_plan", plan="- do it")]),
            LLMResponse(tool_calls=[_call("2", "write_file", path="a.txt", content="x")]),
            LLMResponse(content="stopped"),
        ]
    )
    harness = BaseHarness(
        model=model,
        cwd=tmp_path,
        plan_first=True,
        safety=SafetyPolicy(mode=ApprovalMode.DEFAULT, cwd=tmp_path, approval_callback=deny),
    )
    await harness.run("build")
    assert not (tmp_path / "a.txt").exists()
    assert harness.state.metadata["plan_approved"] is False


async def test_plan_first_off_by_default_has_no_submit_plan(tmp_path: Path) -> None:
    harness = BaseHarness(model=MockModel([]), cwd=tmp_path)
    assert "submit_plan" not in {s["name"] for s in harness.tools.schemas()}
    assert {"bg_start", "browser_check", "web_fetch", "todo_write"} <= {
        s["name"] for s in harness.tools.schemas()
    }
