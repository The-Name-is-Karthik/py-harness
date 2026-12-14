"""Unit tests for evolution.grader and the bundled train/test task sets (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from evolution.grader import (
    TaskSpec,
    apply_solution,
    grade_workspace,
    load_task,
    load_tasks,
    pass_rate,
    prepare_workspace,
    run_split,
    run_task,
)
from harness.base import BaseHarness
from harness.llm import MockModel
from harness.types import LLMResponse, ToolCall

ALL_TASKS = [*load_tasks("train"), *load_tasks("test")]


def _solving_factory(task: TaskSpec):
    """Harness factory whose MockModel writes the reference solution via write_file."""
    files = {
        p.relative_to(task.solution_dir).as_posix(): p.read_text(encoding="utf-8")
        for p in task.solution_dir.rglob("*")
        if p.is_file()
    }

    def factory(workspace: Path) -> BaseHarness:
        calls = [
            ToolCall(name="write_file", arguments={"path": name, "content": content})
            for name, content in files.items()
        ]
        model = MockModel(
            [LLMResponse(tool_calls=calls, input_tokens=10, output_tokens=5), LLMResponse(content="done")]
        )
        return BaseHarness(model=model, cwd=workspace, enable_subagents=False)

    return factory


def _idle_factory(workspace: Path) -> BaseHarness:
    return BaseHarness(model=MockModel([LLMResponse(content="nothing to do")]), cwd=workspace)


def test_task_sets_are_sized_and_disjoint() -> None:
    train = load_tasks("train")
    test = load_tasks("test")
    assert len(train) == 18
    assert len(test) == 18
    assert sum(t.id.startswith("hard_") for t in train) == 8
    assert sum(t.id.startswith("hard_") for t in test) == 8
    assert {t.id for t in train}.isdisjoint({t.id for t in test})
    assert all(t.prompt for t in ALL_TASKS)


def test_load_task_rejects_invalid_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_task(tmp_path)


@pytest.mark.parametrize("task", ALL_TASKS, ids=lambda t: f"{t.split}/{t.id}")
async def test_unsolved_task_fails_and_reference_solution_passes(
    task: TaskSpec, tmp_path: Path
) -> None:
    before = tmp_path / "before"
    prepare_workspace(task, before)
    passed, _ = await grade_workspace(task, before)
    assert not passed, "starting state must not already satisfy the grader"

    after = tmp_path / "after"
    prepare_workspace(task, after)
    apply_solution(task, after)
    passed, output = await grade_workspace(task, after)
    assert passed, output


async def test_run_task_passes_with_scripted_solution() -> None:
    task = load_tasks("train")[0]
    result = await run_task(task, _solving_factory(task))
    assert result.passed
    assert result.score == 1.0
    assert result.turns == 2
    assert result.total_tokens == 15
    assert result.final_text == "done"
    assert any(e.type.value == "tool_end" for e in result.events)


async def test_run_task_fails_when_harness_does_nothing() -> None:
    task = load_tasks("test")[0]
    result = await run_task(task, _idle_factory)
    assert not result.passed
    assert result.score == 0.0
    assert "failed" in result.pytest_output.lower() or "error" in result.pytest_output.lower()


async def test_run_task_isolates_source_task_directory() -> None:
    task = load_tasks("train")[0]
    before = sorted(p.name for p in task.setup_dir.iterdir())
    await run_task(task, _solving_factory(task))
    assert sorted(p.name for p in task.setup_dir.iterdir()) == before


async def test_run_task_counts_crashing_harness_as_failure() -> None:
    class Boom(BaseHarness):
        async def run_stream(self, task: str):  # type: ignore[override]
            raise RuntimeError("kaboom")
            yield  # pragma: no cover

    def factory(workspace: Path) -> BaseHarness:
        return Boom(model=MockModel([]), cwd=workspace)

    result = await run_task(load_tasks("train")[0], factory)
    assert not result.passed
    assert any("kaboom" in e for e in result.errors)


async def test_run_split_and_pass_rate() -> None:
    results = await run_split("train", _idle_factory)
    assert len(results) == 18
    assert pass_rate(results) == 0.0
    assert pass_rate([]) == 0.0


async def test_baseline_summary_and_table() -> None:
    from evolution.baseline import format_table, run_baseline, summarize

    task = load_tasks("train")[0]

    results = await run_baseline("train", _idle_factory, repeats=2)
    summary = summarize(results)
    assert summary["runs"] == 36
    assert summary["pass_rate"] == 0.0
    assert summary["tasks"][task.id]["pass_rate"] == 0.0
    table = format_table(summary)
    assert "| Task | Pass rate |" in table
    assert "**Overall**" in table


def test_make_base_factory_builds_yolo_harness(tmp_path: Path, monkeypatch) -> None:
    from evolution import baseline

    monkeypatch.setattr(baseline, "create_model", lambda p, m: MockModel([]))
    harness = baseline.make_base_factory("gemini", None, 7)(tmp_path)
    assert harness.max_turns == 7
    assert harness.safety is not None and harness.safety.mode.value == "yolo"
    assert len(harness.middlewares) == 6


async def test_retrying_model_retries_transient_then_succeeds() -> None:
    from evolution.baseline import RetryingModel

    class Flaky:
        def __init__(self) -> None:
            self.n = 0

        async def complete(self, messages, tools):
            self.n += 1
            if self.n < 3:
                raise RuntimeError("503 UNAVAILABLE high demand")
            return LLMResponse(content="ok")

    flaky = Flaky()
    resp = await RetryingModel(flaky, base_delay=0.0).complete([], [])
    assert resp.content == "ok" and flaky.n == 3


async def test_retrying_model_does_not_retry_permanent_errors() -> None:
    from evolution.baseline import RetryingModel

    class Bad:
        n = 0

        async def complete(self, messages, tools):
            self.n += 1
            raise ValueError("invalid api key")

    bad = Bad()
    with pytest.raises(ValueError):
        await RetryingModel(bad, base_delay=0.0).complete([], [])
    assert bad.n == 1


async def test_baseline_prefix_filter() -> None:
    from evolution.baseline import run_baseline

    results = await run_baseline("test", _idle_factory, prefix="hard_")
    assert len(results) == 8
    assert all(r.task_id.startswith("hard_") for r in results)


def test_infra_failures_excluded_from_pass_rate() -> None:
    from evolution.baseline import format_table, is_infra_failure, summarize
    from evolution.grader import TaskResult

    quota = TaskResult("a", "train", False, errors=["harness crashed: 429 RESOURCE_EXHAUSTED quota"])
    fail = TaskResult("a", "train", False)
    ok = TaskResult("b", "train", True)
    assert is_infra_failure(quota) and not is_infra_failure(fail)
    s = summarize([quota, fail, ok])
    assert s["infra_failures"] == 1 and s["valid_runs"] == 2
    assert s["tasks"]["a"]["pass_rate"] == 0.0 and s["tasks"]["a"]["valid_runs"] == 1
    assert s["pass_rate"] == 0.5
    only_quota = summarize([quota])
    assert only_quota["pass_rate"] is None
    assert "n/a" in format_table(only_quota)
