"""Background processes (dev servers, watchers): start, read logs, stop. Needed to build apps."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import os
import signal
import socket
import tempfile
import time
import weakref
from pathlib import Path

from pydantic import BaseModel, Field

from harness.registry import ToolRegistry, _truncate
from harness.tools import _safe_env

MAX_PROCESSES = 8
_MANAGERS: weakref.WeakSet[ProcessManager] = weakref.WeakSet()


class _Proc:
    def __init__(self, name: str, cmd: str, popen: asyncio.subprocess.Process, log: Path) -> None:
        self.name, self.cmd, self.popen, self.log = name, cmd, popen, log
        self.started = time.monotonic()


class ProcessManager:
    """Owns background processes for one harness; everything is killed on `close()` / exit."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self._procs: dict[str, _Proc] = {}
        self._logdir = Path(tempfile.mkdtemp(prefix="pyh-bg-"))
        _MANAGERS.add(self)

    @staticmethod
    def _port_open(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            return s.connect_ex(("127.0.0.1", port)) == 0

    def _tail(self, proc: _Proc, lines: int) -> str:
        text = proc.log.read_text(encoding="utf-8", errors="replace") if proc.log.exists() else ""
        return _truncate("\n".join(text.splitlines()[-lines:])) or "(no output yet)"

    def _status(self, proc: _Proc) -> str:
        code = proc.popen.returncode
        return "running" if code is None else f"exited with code {code}"

    async def start(self, name: str, cmd: str, port: int | None, wait: float) -> str:
        if name in self._procs and self._procs[name].popen.returncode is None:
            raise ValueError(f"A process named '{name}' is already running; stop it first.")
        if sum(p.popen.returncode is None for p in self._procs.values()) >= MAX_PROCESSES:
            raise ValueError(f"Too many background processes (max {MAX_PROCESSES}).")
        log = self._logdir / f"{name}.log"
        handle = log.open("wb")
        popen = await asyncio.create_subprocess_shell(
            cmd,
            cwd=self.cwd,
            stdout=handle,
            stderr=asyncio.subprocess.STDOUT,
            stdin=asyncio.subprocess.DEVNULL,
            env=_safe_env(),
            start_new_session=True,
        )
        handle.close()
        proc = self._procs[name] = _Proc(name, cmd, popen, log)

        deadline = time.monotonic() + (max(wait, 20.0) if port else wait)
        while time.monotonic() < deadline:
            await asyncio.sleep(0.25)
            if popen.returncode is not None:
                break
            if port and self._port_open(port):
                break
        ready = bool(port and self._port_open(port))
        head = f"'{name}' {self._status(proc)}" + (f"; port {port} is accepting connections" if ready else "")
        if port and not ready and popen.returncode is None:
            head += f"; port {port} is NOT open yet (check bg_logs)"
        return f"{head}\n--- log ---\n{self._tail(proc, 30)}"

    def logs(self, name: str, lines: int) -> str:
        proc = self._get(name)
        return f"'{name}' {self._status(proc)}\n--- log ---\n{self._tail(proc, lines)}"

    def listing(self) -> str:
        if not self._procs:
            return "(no background processes)"
        return "\n".join(f"{p.name}: {self._status(p)}  `{p.cmd}`" for p in self._procs.values())

    async def stop(self, name: str) -> str:
        proc = self._get(name)
        if proc.popen.returncode is None:
            self._kill(proc)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.popen.wait(), timeout=5)
        return f"'{name}' stopped ({self._status(proc)})"

    def _get(self, name: str) -> _Proc:
        if name not in self._procs:
            raise ValueError(f"No process named '{name}'. Running: {self.listing()}")
        return self._procs[name]

    @staticmethod
    def _kill(proc: _Proc) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.popen.pid, signal.SIGTERM)

    def close(self) -> None:
        """Terminate every still-running process (also runs at interpreter exit)."""
        for proc in self._procs.values():
            if proc.popen.returncode is None:
                self._kill(proc)


@atexit.register
def _close_all() -> None:  # pragma: no cover - interpreter shutdown
    for manager in list(_MANAGERS):
        manager.close()


class BgStartArgs(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$", description="Short id, e.g. 'server'.")
    cmd: str = Field(description="Shell command that keeps running, e.g. 'npm run dev'.")
    port: int | None = Field(default=None, ge=1, le=65535, description="Wait until this port accepts connections (up to 20s).")
    wait: float = Field(default=2.0, ge=0, le=30, description="Seconds to wait before reporting status.")


class BgLogsArgs(BaseModel):
    name: str = Field(description="Process name given to bg_start.")
    lines: int = Field(default=60, ge=1, le=500, description="Number of trailing log lines.")


class BgStopArgs(BaseModel):
    name: str = Field(description="Process name given to bg_start.")


class BgListArgs(BaseModel):
    pass


def register_process_tools(registry: ToolRegistry, manager: ProcessManager) -> None:
    async def bg_start(name: str, cmd: str, port: int | None = None, wait: float = 2.0) -> str:
        return await manager.start(name, cmd, port, wait)

    registry.register(
        "bg_start",
        "Start a long-running command (dev server, watcher) in the background and return its "
        "status and first log lines. Use this instead of bash for anything that does not exit. "
        "Pass `port` to wait until a server is accepting connections.",
        BgStartArgs,
        bg_start,
        is_read_only=False,
    )
    registry.register(
        "bg_logs",
        "Show the latest output and status of a background process.",
        BgLogsArgs,
        lambda name, lines=60: manager.logs(name, lines),
        is_read_only=True,
    )
    registry.register(
        "bg_stop", "Stop a background process.", BgStopArgs, manager.stop, is_read_only=False
    )
    registry.register(
        "bg_list",
        "List background processes and whether they are running.",
        BgListArgs,
        lambda: manager.listing(),
        is_read_only=True,
    )
