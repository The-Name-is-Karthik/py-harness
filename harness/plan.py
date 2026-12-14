"""Plan-first mode: no edits or commands until the model submits a plan that gets approved.

`submit_plan` is a normal (non read-only) tool, so the safety policy asks the user to approve it
in `default` mode, showing the plan text; it is auto-approved in `yolo` mode and denied in `plan`
mode. Executing it unlocks mutating tools for the rest of the run.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, Field

from harness.registry import ToolRegistry
from harness.types import HarnessState

PLAN_EXEMPT = frozenset({"submit_plan"})
PLAN_GATE_MESSAGE = (
    "Plan-first mode: you may only read and search until your plan is approved. "
    "Call submit_plan with a short plan (files to create or change, key decisions, how you will "
    "verify) and wait for approval."
)


class SubmitPlanArgs(BaseModel):
    plan: str = Field(min_length=1, description="The proposed plan, in a few short bullet points.")


def register_plan_tool(registry: ToolRegistry, get_state: Callable[[], HarnessState]) -> None:
    def submit_plan(plan: str) -> str:
        get_state().metadata["plan_approved"] = True
        return "Plan approved. You may now make changes; follow the plan and verify your work."

    registry.register(
        "submit_plan",
        "Submit your implementation plan for approval before making any changes. Required first "
        "step when plan-first mode is on.",
        SubmitPlanArgs,
        submit_plan,
        is_read_only=False,
    )
