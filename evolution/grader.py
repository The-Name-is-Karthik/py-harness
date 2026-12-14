"""Isolated temp-dir task runner with deterministic pytest scoring."""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from harness.base import BaseHarness
from harness.types import EventType, HarnessEvent

TASKS_ROOT = Path(__file__).parent / "tasks"
GRADER_FILE = "test_task.py"
Split = Literal["train", "test"]
HarnessFactory = Callable[[Path], BaseHarness]


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """A single deterministic coding task on disk."""

    id: str
    split: str
    path: Path
    prompt: str

    @property
    def setup_dir(self) -> Path:
        return self.path / "setup"

    @property
    def solution_dir(self) -> Path:
        return self.path / "solution"

    @property
    def grader_path(self) -> Path:
        return self.path / GRADER_FILE


@dataclass(slots=True)
class TaskResult:
    """Outcome of running one task through a harness and grading it."""

    task_id: str
    split: str
    passed: bool
    pytest_output: str = ""
    final_text: str = ""
    turns: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    errors: list[str] = field(default_factory=list)
    events: list[HarnessEvent] = field(default_factory=list)

    @property
    def score(self) -> float:
        return 1.0 if self.passed else 0.0


def load_task(path: Path | str) -> TaskSpec:
    """Load one task directory (prompt.md, setup/, solution/, test_task.py)."""
    root = Path(path)
    prompt_file = root / "prompt.md"
    if not prompt_file.is_file() or not (root / GRADER_FILE).is_file():
        raise ValueError(f"Invalid task directory: {root}")
    return TaskSpec(
        id=root.name,
        split=root.parent.name,
        path=root,
        prompt=prompt_file.read_text(encoding="utf-8").strip(),
    )


def load_tasks(split: Split, root: Path | str = TASKS_ROOT) -> list[TaskSpec]:
    """Load every task in a split, sorted by id."""
    split_dir = Path(root) / split
    return [load_task(p) for p in sorted(split_dir.iterdir()) if p.is_dir()]


def prepare_workspace(task: TaskSpec, workspace: Path) -> None:
    """Copy the task's starting files into a fresh workspace."""
    shutil.copytree(task.setup_dir, workspace, dirs_exist_ok=True)


def apply_solution(task: TaskSpec, workspace: Path) -> None:
    """Overlay the reference solution (used to validate tasks, never shown to agents)."""
    shutil.copytree(task.solution_dir, workspace, dirs_exist_ok=True)


async def grade_workspace(
    task: TaskSpec,
    workspace: Path,
    timeout: float = 60.0,
) -> tuple[bool, str]:
    """Run the task's pytest grader against a workspace; return (passed, output)."""
    shutil.copyfile(task.grader_path, workspace / GRADER_FILE)
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        GRADER_FILE,
        cwd=str(workspace),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return False, f"Grader timed out after {timeout}s"
    return proc.returncode == 0, out_b.decode("utf-8", errors="replace")


async def run_task(
    task: TaskSpec,
    harness_factory: HarnessFactory,
    *,
    grade_timeout: float = 60.0,
) -> TaskResult:
    """Run a task in an isolated temp dir with a fresh harness, then grade it."""
    with tempfile.TemporaryDirectory(prefix=f"pyh-{task.id}-") as tmp:
        workspace = Path(tmp).resolve() / "work"
        prepare_workspace(task, workspace)
        harness = harness_factory(workspace)
        events: list[HarnessEvent] = []
        final_text = ""
        try:
            async for ev in harness.run_stream(task.prompt):
                events.append(ev)
                if ev.type == EventType.DONE:
                    final_text = str(ev.data.get("final_text", ""))
        except Exception as exc:  # noqa: BLE001 - a crashing harness is a failed task
            harness.state.errors.append(f"harness crashed: {exc}")
        passed, output = await grade_workspace(task, workspace, grade_timeout)
        return TaskResult(
            task_id=task.id,
            split=task.split,
            passed=passed,
            pytest_output=output,
            final_text=final_text,
            turns=harness.state.turn_count,
            total_tokens=harness.state.total_tokens,
            cost_usd=harness.state.total_cost_usd,
            errors=list(harness.state.errors),
            events=events,
        )


async def run_split(
    split: Split,
    harness_factory: HarnessFactory,
    *,
    root: Path | str = TASKS_ROOT,
) -> list[TaskResult]:
    """Run every task in a split sequentially and return their results."""
    return [await run_task(t, harness_factory) for t in load_tasks(split, root)]


def pass_rate(results: list[TaskResult]) -> float:
    """Fraction of tasks passed (0.0 for an empty list)."""
    return sum(r.score for r in results) / len(results) if results else 0.0
