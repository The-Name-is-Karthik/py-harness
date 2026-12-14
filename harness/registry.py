"""Pydantic-validated ToolRegistry with argument aliasing and output truncation."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from harness.types import INVALID_ARGS_KEY

MAX_OUTPUT_CHARS = 25_000


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n... [truncated {omitted} chars]"


# Models often guess argument names from other agents' tools; map common guesses.
ARG_ALIASES: dict[str, str] = {
    "command": "cmd",
    "file_path": "path",
    "filepath": "path",
    "filename": "path",
    "file": "path",
    "old_string": "search",
    "old_text": "search",
    "new_string": "replace",
    "new_text": "replace",
    "text": "content",
    "regex": "pattern",
}


def _describe_params(schema: type[BaseModel]) -> str:
    required = set(schema.model_json_schema().get("required", []))
    parts = [
        f"{name} ({'required' if name in required else 'optional'})"
        for name in schema.model_fields
    ]
    return ", ".join(parts) or "(none)"


def _normalize_arguments(schema: type[BaseModel], arguments: dict[str, Any]) -> dict[str, Any]:
    """Rename well-known alias keys to the tool's real parameter names."""
    fields = schema.model_fields
    out = dict(arguments)
    for alias, canonical in ARG_ALIASES.items():
        if alias in out and alias not in fields and canonical in fields and canonical not in out:
            out[canonical] = out.pop(alias)
    return out


@dataclass(slots=True)
class RegisteredTool:
    """Metadata and callable for a registered tool."""

    name: str
    description: str
    args_schema: type[BaseModel]
    fn: Callable[..., Awaitable[str] | str]
    is_read_only: bool = False


class ToolRegistry:
    """Registry of Pydantic-validated tools with read-only metadata."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        args_schema: type[BaseModel],
        fn: Callable[..., Awaitable[str] | str],
        *,
        is_read_only: bool = False,
    ) -> None:
        """Register a tool with its Pydantic argument schema."""
        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            args_schema=args_schema,
            fn=fn,
            is_read_only=is_read_only,
        )

    def get(self, name: str) -> RegisteredTool | None:
        """Return a registered tool by name, or None."""
        return self._tools.get(name)

    def is_read_only(self, name: str) -> bool:
        """Return whether the named tool is safe for parallel execution."""
        tool = self._tools.get(name)
        return tool.is_read_only if tool is not None else False

    def schemas(self) -> list[dict[str, Any]]:
        """Return JSON schemas for all registered tools."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.args_schema.model_json_schema(),
            }
            for tool in self._tools.values()
        ]

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Validate arguments via Pydantic and execute the tool."""
        tool = self._tools.get(name)
        if tool is None:
            raise ValueError(f"Unknown tool: {name}")
        raw_invalid = arguments.get(INVALID_ARGS_KEY)
        if raw_invalid is not None:
            raise ValueError(
                f"The arguments for '{name}' were not valid JSON ({raw_invalid[:200]!r}). "
                f"Resend the call with a valid JSON object. "
                f"Expected parameters: {_describe_params(tool.args_schema)}."
            )
        try:
            validated = tool.args_schema.model_validate(
                _normalize_arguments(tool.args_schema, arguments)
            )
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(x) for x in e['loc']) or 'arguments'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ValueError(
                f"Invalid arguments for '{name}': {problems}. "
                f"You sent keys {sorted(arguments)}. "
                f"Expected parameters: {_describe_params(tool.args_schema)}."
            ) from exc
        result = tool.fn(**validated.model_dump())
        if inspect.isawaitable(result):
            result = await result
        return _truncate(str(result))
