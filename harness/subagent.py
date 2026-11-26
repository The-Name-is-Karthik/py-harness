"""Subagent task delegation tool for spawning bounded child BaseHarness runs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from harness.llm import Model
from harness.middleware import StuckDetectorMiddleware, TurnLimitMiddleware
from harness.safety import ApprovalMode, SafetyPolicy
from harness.tools import ToolRegistry, create_default_registry

if TYPE_CHECKING:
    from harness.base import BaseHarness


class DelegateTaskArgs(BaseModel):
    """Arguments for delegating a focused subtask to a child harness."""

    task: str = Field(min_length=1, description="Clear, self-contained subtask instruction.")
    read_only: bool = Field(
        default=False,
        description="If true, run the subagent in PLAN (read-only) mode.",
    )
    max_turns: int = Field(
        default=15,
        ge=1,
        le=50,
        description="Maximum turns allowed for the subagent.",
    )


def register_subagent_tool(
    registry: ToolRegistry,
    *,
    model: Model,
    cwd: str | Path,
    safety: SafetyPolicy | None = None,
    depth: int = 0,
    max_depth: int = 2,
    harness_cls: type[BaseHarness] | None = None,
) -> None:
    """Register the `delegate_task` tool if recursion depth allows."""
    if depth >= max_depth:
        return

    resolved_cwd = Path(cwd).resolve()

    async def delegate_task(
        task: str,
        read_only: bool = False,
        max_turns: int = 15,
    ) -> str:
        from harness.base import BaseHarness

        cls = harness_cls if harness_cls is not None else BaseHarness
        child_safety: SafetyPolicy | None
        if read_only:
            child_safety = SafetyPolicy(mode=ApprovalMode.PLAN, cwd=resolved_cwd)
        elif safety is not None:
            child_safety = SafetyPolicy(
                mode=safety.mode,
                cwd=resolved_cwd,
                approval_callback=safety.approval_callback,
            )
        else:
            child_safety = None

        child_tools = create_default_registry(resolved_cwd)
        child_middlewares: list[Any] = [
            TurnLimitMiddleware(max_turns=max_turns),
            StuckDetectorMiddleware(),
        ]
        child = cls(
            model=model,
            tools=child_tools,
            cwd=resolved_cwd,
            max_turns=max_turns,
            middlewares=child_middlewares,
            safety=child_safety,
            enable_subagents=False,
            subagent_depth=depth + 1,
            max_subagent_depth=max_depth,
        )
        if depth + 1 < max_depth:
            register_subagent_tool(
                child.tools,
                model=model,
                cwd=resolved_cwd,
                safety=child_safety,
                depth=depth + 1,
                max_depth=max_depth,
                harness_cls=cls,
            )

        final_text, child_state = await child.run(task)
        summary = final_text.strip() or "(subagent produced no final text)"
        return (
            f"[Subagent completed in {child_state.turn_count} turns | "
            f"errors={len(child_state.errors)}]\n{summary}"
        )

    registry.register(
        "delegate_task",
        "Delegate a self-contained subtask to a fresh child agent and return its result.",
        DelegateTaskArgs,
        delegate_task,
        is_read_only=False,
    )
