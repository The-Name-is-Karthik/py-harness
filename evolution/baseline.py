"""Baseline runner: run BaseHarness on a task split and report pass rate.

Usage: python -m evolution.baseline --provider gemini --split train --repeats 1
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from evolution.grader import (
    HarnessFactory,
    Split,
    TaskResult,
    load_tasks,
    pass_rate,
    run_task,
)
from harness.base import BaseHarness
from harness.llm import create_model
from harness.middleware import default_middlewares
from harness.retry import TRANSIENT_MARKERS, RetryingModel
from harness.safety import ApprovalMode, SafetyPolicy


def is_infra_failure(result: TaskResult) -> bool:
    """True when a run crashed on a provider outage/quota error, not on the task itself."""
    return any(
        e.startswith("harness crashed:") and any(m.lower() in e.lower() for m in TRANSIENT_MARKERS)
        for e in result.errors
    )


def make_base_factory(
    provider: str, model_name: str | None, max_turns: int, *, self_check: bool = True
) -> HarnessFactory:
    """Factory building a fresh BaseHarness (yolo inside a throwaway temp workspace)."""

    def factory(workspace: Path) -> BaseHarness:
        model = RetryingModel(create_model(provider, model_name))
        return BaseHarness(
            model=model,
            cwd=workspace,
            max_turns=max_turns,
            middlewares=default_middlewares(
                model, max_turns=max_turns, max_cost_usd=0.50, max_tokens=400_000
            ),
            safety=SafetyPolicy(mode=ApprovalMode.YOLO, cwd=workspace),
            enable_subagents=False,
            self_check=self_check,
        )

    return factory


async def run_baseline(
    split: Split,
    factory: HarnessFactory,
    *,
    repeats: int = 1,
    prefix: str = "",
) -> list[TaskResult]:
    """Run every task in `split` (optionally only ids starting with `prefix`) `repeats` times."""
    results: list[TaskResult] = []
    for task in load_tasks(split):
        if not task.id.startswith(prefix):
            continue
        for _ in range(repeats):
            results.append(await run_task(task, factory))
    return results


def summarize(results: list[TaskResult]) -> dict[str, Any]:
    """Aggregate per-task pass rates; provider-outage runs are excluded and counted separately."""
    valid = [r for r in results if not is_infra_failure(r)]
    per_task: dict[str, list[TaskResult]] = {}
    for r in results:
        per_task.setdefault(r.task_id, []).append(r)
    tasks: dict[str, Any] = {}
    for tid, rs in per_task.items():
        ok = [r for r in rs if not is_infra_failure(r)]
        tasks[tid] = {
            "pass_rate": pass_rate(ok) if ok else None,
            "valid_runs": len(ok),
            "infra_failures": len(rs) - len(ok),
            "avg_turns": sum(r.turns for r in ok) / len(ok) if ok else 0.0,
            "errors": [e for r in rs for e in r.errors],
        }
    return {
        "pass_rate": pass_rate(valid) if valid else None,
        "runs": len(results),
        "valid_runs": len(valid),
        "infra_failures": len(results) - len(valid),
        "total_tokens": sum(r.total_tokens for r in results),
        "total_cost_usd": round(sum(r.cost_usd for r in results), 6),
        "tasks": tasks,
    }


def _pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.0%}"


def format_table(summary: dict[str, Any]) -> str:
    """Render a Markdown table of per-task results."""
    lines = ["| Task | Pass rate | Valid runs | Infra failures | Avg turns |", "|---|---|---|---|---|"]
    for tid, row in summary["tasks"].items():
        lines.append(
            f"| {tid} | {_pct(row['pass_rate'])} | {row['valid_runs']} "
            f"| {row['infra_failures']} | {row['avg_turns']:.1f} |"
        )
    lines.append(
        f"| **Overall** | **{_pct(summary['pass_rate'])}** | {summary['valid_runs']} "
        f"| {summary['infra_failures']} | |"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default="gemini", choices=["gemini", "anthropic", "openai", "nvidia"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--prefix", default="", help="Only run task ids with this prefix, e.g. hard_.")
    parser.add_argument("--max-turns", type=int, default=25)
    parser.add_argument(
        "--no-self-check", action="store_true", help="disable the pre-finish self-check nudge"
    )
    parser.add_argument("--out", type=Path, default=None, help="Write JSON summary here.")
    args = parser.parse_args(argv)

    factory = make_base_factory(
        args.provider, args.model, args.max_turns, self_check=not args.no_self_check
    )
    results = asyncio.run(run_baseline(args.split, factory, repeats=args.repeats, prefix=args.prefix))
    summary = summarize(results)
    print(format_table(summary))
    print(f"\nRuns: {summary['runs']}  Tokens: {summary['total_tokens']}  "
          f"Cost: ${summary['total_cost_usd']:.4f}")
    if args.out is not None:
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
