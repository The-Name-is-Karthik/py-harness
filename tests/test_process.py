"""Background process tools (local subprocesses only, no external network)."""

from __future__ import annotations

import asyncio
import socket
import sys
from pathlib import Path

import httpx
import pytest

from harness.process import ProcessManager, register_process_tools
from harness.registry import ToolRegistry
from harness.safety import ApprovalMode, SafetyPolicy


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def tools(tmp_path: Path):
    manager = ProcessManager(tmp_path)
    registry = ToolRegistry()
    register_process_tools(registry, manager)
    yield registry, manager
    manager.close()


async def test_start_server_wait_for_port_logs_and_stop(tools, tmp_path: Path) -> None:
    registry, _ = tools
    (tmp_path / "index.html").write_text("hello-bg")
    port = _free_port()
    out = await registry.execute(
        "bg_start", {"name": "web", "cmd": f"{sys.executable} -m http.server {port}", "port": port}
    )
    assert "running" in out and f"port {port} is accepting connections" in out
    async with httpx.AsyncClient() as client:
        assert (await client.get(f"http://127.0.0.1:{port}/index.html")).text == "hello-bg"
    assert "GET /index.html" in await registry.execute("bg_logs", {"name": "web"})
    assert "web: running" in await registry.execute("bg_list", {})
    assert "stopped" in await registry.execute("bg_stop", {"name": "web"})
    assert "exited" in await registry.execute("bg_logs", {"name": "web"})


async def test_early_exit_reports_error_output(tools) -> None:
    registry, _ = tools
    cmd = f"{sys.executable} -c \"import sys; print('boom'); sys.exit(3)\""
    out = await registry.execute("bg_start", {"name": "bad", "cmd": cmd})
    assert "exited with code 3" in out and "boom" in out


async def test_duplicate_unknown_and_invalid_name(tools) -> None:
    registry, _ = tools
    await registry.execute("bg_start", {"name": "s", "cmd": "sleep 30"})
    with pytest.raises(ValueError, match="already running"):
        await registry.execute("bg_start", {"name": "s", "cmd": "sleep 30"})
    with pytest.raises(ValueError, match="No process named 'zzz'"):
        await registry.execute("bg_logs", {"name": "zzz"})
    with pytest.raises(ValueError, match="Invalid arguments"):
        await registry.execute("bg_start", {"name": "bad name!", "cmd": "x"})


async def test_close_kills_processes_and_secrets_are_scrubbed(tools, monkeypatch) -> None:
    registry, manager = tools
    monkeypatch.setenv("MY_API_KEY", "super-secret")
    cmd = f"{sys.executable} -c \"import os; print('KEY=' + str(os.environ.get('MY_API_KEY')))\""
    assert "KEY=None" in await registry.execute("bg_start", {"name": "env", "cmd": cmd})
    await registry.execute("bg_start", {"name": "long", "cmd": "sleep 60"})
    manager.close()
    await asyncio.sleep(0.5)
    assert "exited" in await registry.execute("bg_logs", {"name": "long"})


async def test_safety_deny_floor_covers_bg_start(tmp_path: Path) -> None:
    policy = SafetyPolicy(mode=ApprovalMode.YOLO, cwd=tmp_path)
    check = await policy.check_tool("bg_start", {"name": "x", "cmd": "rm -rf /"}, is_read_only=False)
    assert not check.allowed


async def test_bash_stops_leftover_background_children(tmp_path: Path) -> None:
    from harness.tools import create_default_registry

    registry = create_default_registry(tmp_path)
    out = await registry.execute("bash", {"cmd": "sleep 300 > /dev/null 2>&1 &\necho started"})
    assert "started" in out and "were stopped" in out and "bg_start" in out
    clean = await registry.execute("bash", {"cmd": "echo plain"})
    assert "plain" in clean and "were stopped" not in clean
    for _ in range(20):  # SIGKILL delivery is asynchronous
        if not any("sleep 300" in line for line in _ps()):
            break
        await asyncio.sleep(0.1)
    assert not any("sleep 300" in line for line in _ps())


def _ps() -> list[str]:
    import subprocess

    return subprocess.run(["ps", "-eo", "cmd"], capture_output=True, text=True, check=False).stdout.splitlines()
