"""LLM provider protocol, deterministic MockModel, and the provider factory."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from harness.providers import (
    NVIDIA_BASE_URL,
    NVIDIA_DEFAULT_MODEL,
    AnthropicModel,
    GeminiModel,
    OpenAIModel,
)
from harness.types import LLMResponse, Message

__all__ = [
    "NVIDIA_BASE_URL",
    "NVIDIA_DEFAULT_MODEL",
    "AnthropicModel",
    "GeminiModel",
    "MockModel",
    "Model",
    "OpenAIModel",
    "create_model",
]


@runtime_checkable
class Model(Protocol):
    """Protocol for all async LLM provider implementations."""

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Generate a completion given conversation messages and JSON tool schemas."""
        ...


class MockModel:
    """Deterministic in-memory Model for unit testing without network calls."""

    def __init__(
        self,
        responses: Sequence[LLMResponse | Callable[[list[Message], list[dict[str, Any]]], LLMResponse]],
    ) -> None:
        self._responses = list(responses)
        self._index = 0
        self.calls: list[tuple[list[Message], list[dict[str, Any]]]] = []

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Return the next scripted response and record the call arguments."""
        self.calls.append((list(messages), list(tools)))
        if self._index >= len(self._responses):
            return LLMResponse(content="", finish_reason="stop")
        item = self._responses[self._index]
        self._index += 1
        if callable(item):
            return item(messages, tools)
        return item

    async def complete_streaming(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_text: Callable[[str], None],
    ) -> LLMResponse:
        """Like `complete`, emitting the text in 8-character deltas (for streaming tests)."""
        response = await self.complete(messages, tools)
        for i in range(0, len(response.content), 8):
            on_text(response.content[i : i + 8])
        return response


def create_model(provider: str = "gemini", model_name: str | None = None) -> Model:
    """Instantiate a Model adapter ('gemini', 'anthropic', 'openai' or 'nvidia' via NIM)."""
    normalized = provider.strip().lower()
    if normalized == "gemini":
        return GeminiModel(model_name=model_name)
    if normalized == "anthropic":
        return AnthropicModel(model_name=model_name)
    if normalized == "openai":
        return OpenAIModel(model_name=model_name)
    if normalized == "nvidia":
        return OpenAIModel(
            model_name=model_name or NVIDIA_DEFAULT_MODEL,
            api_key=os.environ.get("NVIDIA_API_KEY"),
            base_url=NVIDIA_BASE_URL,
        )
    raise ValueError(f"Unsupported provider '{provider}'. Choose from: gemini, anthropic, openai, nvidia.")
