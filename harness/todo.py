"""`todo_write` tool: a visible task list the model keeps current while it works."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from harness.registry import ToolRegistry
from harness.types import HarnessState

TodoStatus = Literal["pending", "in_progress", "completed"]
_MARKS = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}


class TodoItem(BaseModel):
    content: str = Field(min_length=1, description="Short imperative description of the step.")
    status: TodoStatus = Field(description="pending, in_progress or completed.")


class TodoWriteArgs(BaseModel):
    todos: list[TodoItem] = Field(description="The COMPLETE task list (replaces the previous one).")


def format_todos(todos: list[dict[str, str]]) -> str:
    if not todos:
        return "(empty todo list)"
    return "\n".join(f"{_MARKS[t['status']]} {t['content']}" for t in todos)


def register_todo_tool(registry: ToolRegistry, get_state: Callable[[], HarnessState]) -> None:
    """Register `todo_write`; the list lives in `state.metadata["todos"]`."""

    def todo_write(todos: list[TodoItem | dict[str, str]]) -> str:
        todos = [t if isinstance(t, TodoItem) else TodoItem.model_validate(t) for t in todos]
        if sum(1 for t in todos if t.status == "in_progress") > 1:
            raise ValueError("At most one todo may be in_progress at a time.")
        items = [t.model_dump() for t in todos]
        get_state().metadata["todos"] = items
        done = sum(1 for t in items if t["status"] == "completed")
        return f"Todo list updated ({done}/{len(items)} done):\n{format_todos(items)}"

    registry.register(
        "todo_write",
        "Create or update your task list for multi-step work. Send the complete list each time; "
        "keep exactly one item in_progress and mark items completed as soon as they are done. "
        "Skip it for trivial one-step tasks.",
        TodoWriteArgs,
        todo_write,
        is_read_only=True,
    )
