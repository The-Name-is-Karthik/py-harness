"""Cheap, deterministic context hygiene: shrink stale tool output before it costs tokens again."""

from __future__ import annotations

from harness.types import HarnessState, Message, Role, ToolCall

PRUNE_MARKER = "[... pruned"


def prune_tool_results(
    messages: list[Message],
    *,
    keep_recent: int = 6,
    min_chars: int = 1_000,
    head_chars: int = 400,
) -> list[Message]:
    """Truncate large tool results older than the `keep_recent` most recent ones.

    The model has already acted on old output (file dumps, test logs), so a short head plus a
    note is enough and avoids paying for it on every later turn. Idempotent; returns new
    Message objects for changed entries and leaves the input list untouched.
    """
    tool_idx = [i for i, m in enumerate(messages) if m.role == Role.TOOL]
    stale = set(tool_idx[: max(0, len(tool_idx) - keep_recent)])
    out: list[Message] = []
    for i, msg in enumerate(messages):
        if i in stale and len(msg.content) > min_chars and PRUNE_MARKER not in msg.content:
            dropped = len(msg.content) - head_chars
            out.append(
                msg.model_copy(
                    update={
                        "content": f"{msg.content[:head_chars]}\n{PRUNE_MARKER} {dropped} chars of "
                        f"old output; re-run the tool if you need it again ...]"
                    }
                )
            )
        else:
            out.append(msg)
    return out


class ToolResultPruneMiddleware:
    """Applies `prune_tool_results` before every model call."""

    def __init__(self, keep_recent: int = 6, min_chars: int = 1_000) -> None:
        self.keep_recent = keep_recent
        self.min_chars = min_chars

    async def before_turn(self, messages: list[Message], state: HarnessState) -> list[Message]:
        return prune_tool_results(messages, keep_recent=self.keep_recent, min_chars=self.min_chars)

    async def after_tool(self, call: ToolCall, result: str, state: HarnessState) -> str:
        return result
