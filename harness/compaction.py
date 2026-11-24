"""Token estimation, threshold compaction, and reactive overflow handling."""

from __future__ import annotations

import json

from harness.llm import Model
from harness.types import Message, Role

DEFAULT_COMPACT_AT_TOKENS = 80_000
DEFAULT_KEEP_RATIO = 0.30

_COMPACTION_PROMPT = (
    "Summarize the following conversation history concisely into these exact sections:\n"
    "## Objective\n"
    "## Decisions\n"
    "## Modified Files\n"
    "## Open Issues\n"
    "Preserve exact file paths, symbol names, command results, and errors."
)

_CONTEXT_ERROR_MARKERS = (
    "context_length",
    "context length",
    "maximum context",
    "token limit",
    "too many tokens",
    "prompt is too long",
    "exceeds the maximum",
)


def estimate_tokens(messages: list[Message]) -> int:
    """Estimate token count using chars // 4 across message content and tool calls."""
    total_chars = 0
    for msg in messages:
        total_chars += len(msg.content)
        for tc in msg.tool_calls:
            total_chars += len(tc.name) + len(json.dumps(tc.arguments, sort_keys=True))
    return total_chars // 4


def is_context_length_error(exc: Exception) -> bool:
    """Return True if an exception indicates a model context-length overflow."""
    text = str(exc).lower()
    return any(marker in text for marker in _CONTEXT_ERROR_MARKERS)


def _find_safe_split_index(convo: list[Message], keep_ratio: float) -> int:
    """Find a split index keeping ~keep_ratio tail without splitting tool-call/result pairs."""
    if len(convo) <= 2:
        return 0
    split_idx = max(1, int(len(convo) * (1.0 - keep_ratio)))
    if split_idx >= len(convo):
        split_idx = len(convo) - 1

    # Never start the kept tail on an orphaned Role.TOOL message;
    # walk backward to include its originating Role.ASSISTANT(tool_calls=...) message.
    while split_idx > 0 and convo[split_idx].role == Role.TOOL:
        split_idx -= 1

    return split_idx


def _format_messages_for_summary(messages: list[Message]) -> str:
    lines: list[str] = []
    for msg in messages:
        if msg.tool_calls:
            calls = ", ".join(f"{tc.name}({json.dumps(tc.arguments)})" for tc in msg.tool_calls)
            lines.append(f"[{msg.role.value}] {msg.content} [tool_calls: {calls}]")
        elif msg.role == Role.TOOL:
            lines.append(f"[tool:{msg.name or ''}] {msg.content[:1000]}")
        else:
            lines.append(f"[{msg.role.value}] {msg.content}")
    return "\n".join(lines)


async def compact_messages(
    messages: list[Message],
    model: Model,
    *,
    compact_at_tokens: int = DEFAULT_COMPACT_AT_TOKENS,
    keep_ratio: float = DEFAULT_KEEP_RATIO,
    force: bool = False,
) -> tuple[list[Message], bool]:
    """Compact middle turns via LLM summary while preserving system prompt and tail turns."""
    if not force and estimate_tokens(messages) < compact_at_tokens:
        return messages, False

    sys_msgs: list[Message] = []
    convo_start = 0
    for idx, msg in enumerate(messages):
        if msg.role == Role.SYSTEM:
            sys_msgs.append(msg)
            convo_start = idx + 1
        else:
            break

    convo = messages[convo_start:]
    split_idx = _find_safe_split_index(convo, keep_ratio)
    if split_idx <= 0:
        return messages, False

    middle = convo[:split_idx]
    tail = convo[split_idx:]

    summary_input = [
        Message(role=Role.SYSTEM, content=_COMPACTION_PROMPT),
        Message(role=Role.USER, content=_format_messages_for_summary(middle)),
    ]
    response = await model.complete(summary_input, [])
    summary_text = response.content.strip() or "(empty summary)"

    compacted_msg = Message(
        role=Role.USER,
        content=f"[Compacted Conversation Summary]\n{summary_text}",
    )
    return [*sys_msgs, compacted_msg, *tail], True
