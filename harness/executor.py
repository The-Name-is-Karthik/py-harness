"""Tool-call execution phase: safety checks, parallel/serial dispatch, middleware, events."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from harness.middleware import MiddlewareHaltError
from harness.plan import PLAN_EXEMPT, PLAN_GATE_MESSAGE
from harness.types import EventType, HarnessEvent, Message, Role, ToolCall

if TYPE_CHECKING:
    from harness.base import BaseHarness

Result = tuple[ToolCall, str, bool]


def partition_tool_calls(harness: BaseHarness, calls: list[ToolCall]) -> list[tuple[bool, list[ToolCall]]]:
    """Group consecutive read-only calls so they can run in parallel; mutations stay serial."""
    batches: list[tuple[bool, list[ToolCall]]] = []
    for tc in calls:
        read_only = harness.tools.is_read_only(tc.name)
        if read_only and batches and batches[-1][0]:
            batches[-1][1].append(tc)
        else:
            batches.append((read_only, [tc]))
    return batches


async def execute_one(harness: BaseHarness, tc: ToolCall) -> Result:
    """Run one tool call, routing any exception through `on_tool_error`."""
    try:
        return tc, await harness.tools.execute(tc.name, tc.arguments), False
    except Exception as exc:  # noqa: BLE001 - any tool failure becomes a model-visible error
        return tc, harness.on_tool_error(tc.name, tc.arguments, str(exc), harness.state), True


async def execute_tool_calls(
    harness: BaseHarness,
    calls: list[ToolCall],
    messages: list[Message],
    turn: int,
) -> AsyncIterator[HarnessEvent]:
    """Execute the model's tool calls, append TOOL messages, and yield events.

    Raises MiddlewareHaltError if an `after_tool` middleware halts the run.
    """
    for read_only, batch in partition_tool_calls(harness, calls):
        allowed: list[ToolCall] = []
        denied: dict[str, Result] = {}

        for tc in batch:
            if (
                harness.plan_first
                and not harness.state.metadata.get("plan_approved")
                and not harness.tools.is_read_only(tc.name)
                and tc.name not in PLAN_EXEMPT
            ):
                msg = harness.on_tool_error(tc.name, tc.arguments, PLAN_GATE_MESSAGE, harness.state)
                denied[tc.id] = (tc, msg, True)
                continue
            if harness.safety is not None:
                check = await harness.safety.check_tool(
                    tc.name, tc.arguments, is_read_only=harness.tools.is_read_only(tc.name)
                )
                if check.approval_requested:
                    yield HarnessEvent(
                        type=EventType.APPROVAL_REQUIRED,
                        turn=turn,
                        data={
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                            "allowed": check.allowed,
                            "reason": check.reason,
                        },
                    )
                if not check.allowed:
                    reason = check.reason or "Denied by safety policy"
                    msg = harness.on_tool_error(tc.name, tc.arguments, reason, harness.state)
                    denied[tc.id] = (tc, msg, True)
                    continue
            allowed.append(tc)

        for tc in allowed:
            harness.checkpoints.snapshot(tc)

        parallel = read_only and len(allowed) > 1
        for tc in allowed:
            yield HarnessEvent(
                type=EventType.TOOL_START,
                turn=turn,
                data={
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "parallel": parallel,
                },
            )

        if parallel:
            executed = await asyncio.gather(*(execute_one(harness, tc) for tc in allowed))
        else:
            executed = [await execute_one(harness, tc) for tc in allowed]
        by_id = {item[0].id: item for item in executed}

        for tc in batch:
            _, output, is_error = denied.get(tc.id) or by_id[tc.id]
            for mw in harness.middlewares:
                output = await mw.after_tool(tc, output, harness.state)  # may raise halt
            harness.state.tool_history.append(
                {"turn": turn, "name": tc.name, "arguments": tc.arguments, "is_error": is_error}
            )
            if not is_error:
                harness._note_file_change(tc)
            messages.append(
                Message(role=Role.TOOL, content=output, tool_call_id=tc.id, name=tc.name)
            )
            yield HarnessEvent(
                type=EventType.TOOL_END,
                turn=turn,
                data={
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "output": output,
                    "is_error": is_error,
                },
            )


__all__ = ["MiddlewareHaltError", "execute_one", "execute_tool_calls", "partition_tool_calls"]
