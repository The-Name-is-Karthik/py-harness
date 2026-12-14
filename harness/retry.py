"""Retry wrapper for transient provider errors (overload / rate limits)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from harness.llm import Model
from harness.types import LLMResponse, Message

TRANSIENT_MARKERS = (
    "503",
    "429",
    "unavailable",
    "resource_exhausted",
    "overloaded",
    "rate limit",
    "timeout",
    "timed out",
)


def is_transient_error(exc: BaseException) -> bool:
    """Return True if the exception text looks like a retryable provider error."""
    text = str(exc).lower()
    return any(marker in text for marker in TRANSIENT_MARKERS)


class RetryingModel:
    """Wrap a Model, retrying transient errors with capped exponential backoff."""

    def __init__(
        self,
        inner: Model,
        retries: int = 5,
        base_delay: float = 2.0,
        max_delay: float = 60.0,
    ) -> None:
        self.inner = inner
        self.retries = retries
        self.base_delay = base_delay
        self.max_delay = max_delay

    async def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> LLMResponse:
        """Call the inner model, retrying transient failures; re-raise anything else."""
        for attempt in range(self.retries + 1):
            try:
                return await self.inner.complete(messages, tools)
            except Exception as exc:
                if attempt == self.retries or not is_transient_error(exc):
                    raise
                await asyncio.sleep(min(self.base_delay * 2**attempt, self.max_delay))
        raise RuntimeError("unreachable")  # pragma: no cover

    async def complete_streaming(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_text: Callable[[str], None],
    ) -> LLMResponse:
        """Stream when the inner model can; retry only before any text has been emitted."""
        inner_stream = getattr(self.inner, "complete_streaming", None)
        if inner_stream is None:
            return await self.complete(messages, tools)
        emitted = False

        def sink(text: str) -> None:
            nonlocal emitted
            emitted = True
            on_text(text)

        for attempt in range(self.retries + 1):
            try:
                return await inner_stream(messages, tools, sink)
            except Exception as exc:
                if emitted or attempt == self.retries or not is_transient_error(exc):
                    raise
                await asyncio.sleep(min(self.base_delay * 2**attempt, self.max_delay))
        raise RuntimeError("unreachable")  # pragma: no cover
