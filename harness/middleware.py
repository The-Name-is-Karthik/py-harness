"""Async middleware protocol and built-in operational safeguards."""

from __future__ import annotations

import hashlib
import json
from typing import Protocol, runtime_checkable

from harness.compaction import (
    DEFAULT_COMPACT_AT_TOKENS,
    DEFAULT_KEEP_RATIO,
    compact_messages,
)
from harness.llm import Model
from harness.pruning import ToolResultPruneMiddleware
from harness.types import HarnessState, Message, ToolCall


class MiddlewareHaltError(RuntimeError):
    """Raised by middleware to halt the harness loop gracefully."""


@runtime_checkable
class Middleware(Protocol):
    """Protocol for turn-level and tool-level middleware."""

    async def before_turn(
        self,
        messages: list[Message],
        state: HarnessState,
    ) -> list[Message]:
        """Run before each LLM turn; may transform messages or raise MiddlewareHaltError."""
        ...

    async def after_tool(
        self,
        call: ToolCall,
        result: str,
        state: HarnessState,
    ) -> str:
        """Run after each tool execution; may annotate result or raise MiddlewareHaltError."""
        ...


class TurnLimitMiddleware:
    """Halts execution when turn_count exceeds max_turns."""

    def __init__(self, max_turns: int = 50) -> None:
        self.max_turns = max_turns

    async def before_turn(
        self,
        messages: list[Message],
        state: HarnessState,
    ) -> list[Message]:
        run_turns = state.turn_count - int(state.metadata.get("run_start_turn", 0))
        if run_turns > self.max_turns:
            raise MiddlewareHaltError(f"Turn limit exceeded ({self.max_turns}).")
        return messages

    async def after_tool(
        self,
        call: ToolCall,
        result: str,
        state: HarnessState,
    ) -> str:
        return result


class CostCapMiddleware:
    """Halts execution when total_cost_usd reaches or exceeds max_cost_usd."""

    def __init__(self, max_cost_usd: float = 2.00) -> None:
        self.max_cost_usd = max_cost_usd

    async def before_turn(
        self,
        messages: list[Message],
        state: HarnessState,
    ) -> list[Message]:
        if state.total_cost_usd >= self.max_cost_usd:
            raise MiddlewareHaltError(
                f"Cost cap exceeded (${state.total_cost_usd:.4f} >= ${self.max_cost_usd:.4f})."
            )
        return messages

    async def after_tool(
        self,
        call: ToolCall,
        result: str,
        state: HarnessState,
    ) -> str:
        return result


class TokenBudgetMiddleware:
    """Halts execution once total tokens used reach max_tokens (works for $0-cost models)."""

    def __init__(self, max_tokens: int = 1_000_000) -> None:
        self.max_tokens = max_tokens

    async def before_turn(
        self,
        messages: list[Message],
        state: HarnessState,
    ) -> list[Message]:
        if state.total_tokens >= self.max_tokens:
            raise MiddlewareHaltError(
                f"Token budget exceeded ({state.total_tokens} >= {self.max_tokens})."
            )
        return messages

    async def after_tool(
        self,
        call: ToolCall,
        result: str,
        state: HarnessState,
    ) -> str:
        return result


class StuckDetectorMiddleware:
    """Detects a tool call repeated with identical arguments AND an identical result.

    Re-running the same command is fine while its output keeps changing (for example running
    the tests after each fix); it only counts as stuck when nothing observable changes.
    """

    def __init__(self, warn_after: int = 2, halt_after: int = 5) -> None:
        self.warn_after = warn_after
        self.halt_after = halt_after
        self._seen: dict[str, tuple[str, int]] = {}
        self._run_marker = 0

    @staticmethod
    def _hash_call(call: ToolCall) -> str:
        payload = json.dumps(
            {"name": call.name, "arguments": call.arguments},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    async def before_turn(
        self,
        messages: list[Message],
        state: HarnessState,
    ) -> list[Message]:
        return messages

    async def after_tool(
        self,
        call: ToolCall,
        result: str,
        state: HarnessState,
    ) -> str:
        marker = int(state.metadata.get("run_start_turn", 0))
        if marker != self._run_marker:
            self._seen.clear()
            self._run_marker = marker
        digest = self._hash_call(call)
        outcome = hashlib.sha256(result.encode("utf-8")).hexdigest()
        previous_outcome, previous_count = self._seen.get(digest, ("", 0))
        count = previous_count + 1 if previous_outcome == outcome else 1
        self._seen[digest] = (outcome, count)

        if count >= self.halt_after:
            raise MiddlewareHaltError(
                f"StuckDetector: tool '{call.name}' repeated {count} times with identical args."
            )
        if count >= self.warn_after:
            return (
                f"{result}\n"
                f"[WARNING: Identical tool call '{call.name}' repeated {count} times. "
                "Change your approach or arguments.]"
            )
        return result


class AutoCompactMiddleware:
    """Triggers threshold compaction before a turn when token estimate exceeds limit."""

    def __init__(
        self,
        model: Model,
        compact_at_tokens: int = DEFAULT_COMPACT_AT_TOKENS,
        keep_ratio: float = DEFAULT_KEEP_RATIO,
    ) -> None:
        self.model = model
        self.compact_at_tokens = compact_at_tokens
        self.keep_ratio = keep_ratio

    async def before_turn(
        self,
        messages: list[Message],
        state: HarnessState,
    ) -> list[Message]:
        compacted_msgs, did_compact = await compact_messages(
            messages,
            self.model,
            compact_at_tokens=self.compact_at_tokens,
            keep_ratio=self.keep_ratio,
        )
        if did_compact:
            state.metadata["_compacted"] = True
        return compacted_msgs

    async def after_tool(
        self,
        call: ToolCall,
        result: str,
        state: HarnessState,
    ) -> str:
        return result


def default_middlewares(
    model: Model,
    *,
    max_turns: int = 50,
    max_cost_usd: float = 2.00,
    max_tokens: int = 1_000_000,
) -> list[Middleware]:
    """Standard production stack: turn/cost/token limits, stuck detection, auto-compaction."""
    return [
        TurnLimitMiddleware(max_turns=max_turns),
        CostCapMiddleware(max_cost_usd=max_cost_usd),
        TokenBudgetMiddleware(max_tokens=max_tokens),
        StuckDetectorMiddleware(),
        ToolResultPruneMiddleware(),
        AutoCompactMiddleware(model=model),
    ]
