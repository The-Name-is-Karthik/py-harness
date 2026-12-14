"""System-prompt building blocks: environment facts and a short working-method guide."""

from __future__ import annotations

import platform
import shutil
from pathlib import Path

WORKFLOW_GUIDE = """\
How to work:
1. Read the task and every file it references (specs, tests, existing code) fully before writing code.
2. Create new files with write_file; change existing files with small search_replace edits. \
Paths are relative to the working directory.
3. When several tool calls are independent (for example reading multiple files), issue them \
together in one turn instead of one per turn.
3b. For tasks with three or more steps, keep a task list with todo_write and update it as you go.
4. Verify your work by running it: the project's tests if they exist, otherwise a short script \
that checks EVERY requirement in the task or spec, including edge cases and error cases. \
One happy-path check is not enough.
4b. Never run servers or watchers with bash (it would hang). Start them with bg_start, read output \
with bg_logs, and check web pages with browser_check. Use web_fetch to read library docs.
5. If a command fails, change something before retrying. Never repeat an identical failing command.
6. Keep behavior the task does not mention unchanged (including exception types and names).
7. Before finishing, re-read the requirements and confirm each one is implemented exactly as \
named: function and class names, signatures, return types, exception types. Then reply with a \
brief summary of what you changed."""


def python_command() -> str:
    """Name of the Python interpreter available on PATH (`python` or `python3`)."""
    return "python" if shutil.which("python") else "python3"


def environment_note(cwd: str | Path) -> str:
    """One-paragraph description of the runtime environment the agent is working in."""
    return (
        f"Working directory: {cwd}\n"
        f"Platform: {platform.system()} ({platform.machine()}). Shell commands run via /bin/sh "
        f"in that directory. Use `{python_command()}` to run Python."
    )
