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
        if state.turn_count > self.max_turns:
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


class StuckDetectorMiddleware:
    """Detects repeated identical tool calls using SHA-256 of (name, sorted JSON args)."""

    def __init__(self, warn_after: int = 2, halt_after: int = 5) -> None:
        self.warn_after = warn_after
        self.halt_after = halt_after
        self._counts: dict[str, int] = {}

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
        digest = self._hash_call(call)
        count = self._counts.get(digest, 0) + 1
        self._counts[digest] = count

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
