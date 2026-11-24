"""Deterministic local tools and Pydantic-validated ToolRegistry."""

from __future__ import annotations

import asyncio
import inspect
import os
import re
import shutil
import signal
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

MAX_OUTPUT_CHARS = 25_000


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n... [truncated {omitted} chars]"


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
        validated = tool.args_schema.model_validate(arguments)
        result = tool.fn(**validated.model_dump())
        if inspect.isawaitable(result):
            return str(await result)
        return str(result)


class BashArgs(BaseModel):
    cmd: str = Field(description="Shell command to execute.")
    timeout: int = Field(default=120, ge=1, le=600, description="Timeout in seconds.")


class ReadFileArgs(BaseModel):
    path: str = Field(description="File path relative to workspace or absolute.")
    offset: int = Field(default=0, ge=0, description="0-based starting line index.")
    limit: int = Field(default=500, ge=1, le=5000, description="Maximum lines to read.")


class WriteFileArgs(BaseModel):
    path: str = Field(description="File path to create or overwrite.")
    content: str = Field(description="UTF-8 content to write.")


class SearchReplaceArgs(BaseModel):
    path: str = Field(description="Target file path.")
    search: str = Field(description="Exact unique substring to find.")
    replace: str = Field(description="Replacement text.")


class GlobFilesArgs(BaseModel):
    pattern: str = Field(description="Glob pattern relative to workspace root.")


class GrepFilesArgs(BaseModel):
    pattern: str = Field(description="Regular expression pattern to search for.")
    path: str = Field(default=".", description="File or directory path to search.")


def _resolve_path(cwd: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (cwd / p)


def create_default_registry(cwd: Path | str = ".") -> ToolRegistry:
    """Create a ToolRegistry populated with the 6 core coding tools."""
    root = Path(cwd).resolve()
    registry = ToolRegistry()

    async def bash(cmd: str, timeout: int = 120) -> str:
        proc = await asyncio.create_subprocess_shell(
            cmd,
            cwd=str(root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError as exc:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            raise TimeoutError(f"Command timed out after {timeout}s: {cmd}") from exc

        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        parts: list[str] = []
        if stdout:
            parts.append(stdout.rstrip("\n"))
        if stderr:
            clean_err = stderr.rstrip("\n")
            parts.append(f"[stderr]\n{clean_err}")
        combined = "\n".join(parts) if parts else "(no output)"
        if proc.returncode != 0:
            combined = f"Exit code: {proc.returncode}\n{combined}"
        return _truncate(combined)

    def read_file(path: str, offset: int = 0, limit: int = 500) -> str:
        target = _resolve_path(root, path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory: {path}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        selected = lines[offset : offset + limit]
        numbered = [f"{idx}: {line}" for idx, line in enumerate(selected, start=offset + 1)]
        if not numbered:
            return "(empty)"
        return _truncate("\n".join(numbered))

    def write_file(path: str, content: str) -> str:
        target = _resolve_path(root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        line_count = len(content.splitlines())
        return f"Wrote {len(content)} chars ({line_count} lines) to {path}"

    def search_replace(path: str, search: str, replace: str) -> str:
        if not search:
            raise ValueError("search string must not be empty")
        target = _resolve_path(root, path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        text = target.read_text(encoding="utf-8")
        count = text.count(search)
        if count == 0:
            raise ValueError(f"Error: search text not found in {path}")
        if count > 1:
            raise ValueError(
                f"Error: search text matched {count} times in {path}; must match exactly once"
            )
        updated = text.replace(search, replace, 1)
        target.write_text(updated, encoding="utf-8")
        return f"Replaced 1 occurrence in {path}"

    def glob_files(pattern: str) -> str:
        matches = sorted(
            p.relative_to(root).as_posix()
            for p in root.glob(pattern)
            if p.is_file()
        )
        if not matches:
            return "(no matches)"
        return _truncate("\n".join(matches))

    async def grep_files(pattern: str, path: str = ".") -> str:
        target = _resolve_path(root, path)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        rg_bin = shutil.which("rg")
        if rg_bin:
            proc = await asyncio.create_subprocess_exec(
                rg_bin,
                "--line-number",
                "--no-heading",
                "--color=never",
                "--sort=path",
                pattern,
                str(target),
                cwd=str(root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await proc.communicate()
            if proc.returncode == 0:
                return _truncate(stdout_b.decode("utf-8", errors="replace").rstrip("\n"))
            if proc.returncode == 1:
                return "(no matches)"
            err = stderr_b.decode("utf-8", errors="replace").strip()
            raise ValueError(f"grep error: {err}")

        regex = re.compile(pattern)
        files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        hits: list[str] = []
        for file_path in files:
            try:
                content = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel = file_path.relative_to(root).as_posix() if file_path.is_relative_to(root) else str(file_path)
            for idx, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    hits.append(f"{rel}:{idx}:{line}")
        return _truncate("\n".join(hits)) if hits else "(no matches)"

    registry.register(
        "bash",
        "Execute a shell command in the workspace.",
        BashArgs,
        bash,
        is_read_only=False,
    )
    registry.register(
        "read_file",
        "Read numbered lines from a file.",
        ReadFileArgs,
        read_file,
        is_read_only=True,
    )
    registry.register(
        "write_file",
        "Write UTF-8 content to a file, creating parent directories.",
        WriteFileArgs,
        write_file,
        is_read_only=False,
    )
    registry.register(
        "search_replace",
        "Replace an exact unique substring in a file.",
        SearchReplaceArgs,
        search_replace,
        is_read_only=False,
    )
    registry.register(
        "glob_files",
        "Find files matching a glob pattern.",
        GlobFilesArgs,
        glob_files,
        is_read_only=True,
    )
    registry.register(
        "grep_files",
        "Search files for lines matching a regex pattern.",
        GrepFilesArgs,
        grep_files,
        is_read_only=True,
    )
    return registry
