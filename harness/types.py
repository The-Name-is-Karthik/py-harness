"""Core Pydantic data models for py-harness."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Role(StrEnum):
    """Chat message role."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


# Marker key: a provider returned tool arguments that were not valid JSON.
INVALID_ARGS_KEY = "_invalid_json_arguments"


class ToolCall(BaseModel):
    """A single tool invocation requested by the LLM."""

    id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought_signature: str | None = None


class Message(BaseModel):
    """A conversation message exchanged with the LLM or tool runtime."""

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMResponse(BaseModel):
    """Normalized response returned by any Model implementation."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    finish_reason: str = "stop"


class HarnessState(BaseModel):
    """Mutable session state tracked across a harness run."""

    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    cwd: str = "."
    turn_count: int = 0
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    tool_history: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EventType(StrEnum):
    """Streaming event types emitted by BaseHarness.run_stream."""

    TURN_START = "turn_start"
    TEXT_DELTA = "text_delta"
    TOOL_START = "tool_start"
    TOOL_END = "tool_end"
    APPROVAL_REQUIRED = "approval_required"
    COMPACTED = "compacted"
    ERROR = "error"
    DONE = "done"


EventKind = Literal[
    "turn_start",
    "text_delta",
    "tool_start",
    "tool_end",
    "approval_required",
    "compacted",
    "error",
    "done",
]


class HarnessEvent(BaseModel):
    """Typed streaming event emitted during harness execution."""

    type: EventType
    turn: int = 0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    data: dict[str, Any] = Field(default_factory=dict)
