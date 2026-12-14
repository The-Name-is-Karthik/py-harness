"""Deterministic built-in coding tools: bash, read_file, write_file, search_replace, glob, grep."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
from pathlib import Path

from pydantic import BaseModel, Field

from harness.registry import MAX_OUTPUT_CHARS, RegisteredTool, ToolRegistry, _truncate

__all__ = [
    "MAX_OUTPUT_CHARS",
    "RegisteredTool",
    "ToolRegistry",
    "create_default_registry",
]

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


_SECRET_ENV = re.compile(r"(API_?KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.IGNORECASE)


def _safe_env() -> dict[str, str]:
    """Environment for bash subprocesses with credential-looking variables removed."""
    return {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}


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
            env=_safe_env(),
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

        # Anything the command left running (nohup/&) would outlive the run; stop it and say so.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            leaked = True
        except (ProcessLookupError, PermissionError):
            leaked = False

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
        if leaked:
            combined += (
                "\n[note] Processes this command left running in the background were stopped. "
                "Use bg_start for servers and watchers."
            )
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
        if Path(pattern).is_absolute():
            try:
                pattern = Path(pattern).relative_to(root).as_posix() or "*"
            except ValueError:
                raise ValueError(
                    f"Pattern '{pattern}' is outside the workspace; use a path relative to {root}."
                ) from None
        if ".." in Path(pattern).parts:
            raise ValueError("Patterns may not contain '..'; use a path inside the workspace.")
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
        "Execute a shell command in the workspace directory and return its output and exit code.",
        BashArgs,
        bash,
        is_read_only=False,
    )
    registry.register(
        "read_file",
        "Read lines from a file. Output lines are prefixed with 'N: ' for reference only; that prefix is not part of the file, so never include it in search_replace.",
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
        "Replace an exact, unique substring in an existing file (whitespace must match exactly). Read the file first; for new files or large rewrites use write_file.",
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
