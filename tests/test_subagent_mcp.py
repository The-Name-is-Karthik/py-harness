"""Unit tests for harness.subagent and harness.mcp."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from harness.base import BaseHarness
from harness.llm import MockModel
from harness.mcp import MCPClient, MCPServerConfig
from harness.tools import create_default_registry
from harness.types import LLMResponse, ToolCall


class _InMemoryMCPTransport:
    """Deterministic in-memory MCPTransport for unit tests."""

    def __init__(self) -> None:
        self.started = False
        self.closed = False
        self.notifications: list[str] = []

    async def start(self) -> None:
        self.started = True

    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if method == "initialize":
            return {"protocolVersion": "2024-11-05", "serverInfo": {"name": "mem-mcp"}}
        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": "echo",
                        "description": "Echo input text.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string", "description": "Text to echo."},
                            },
                            "required": ["text"],
                        },
                        "annotations": {"readOnlyHint": True},
                    },
                    {
                        "name": "fail_tool",
                        "description": "Always returns an MCP error.",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            }
        if method == "tools/call":
            assert params is not None
            name = params["name"]
            args = params.get("arguments", {})
            if name == "echo":
                return {"content": [{"type": "text", "text": f"echo:{args['text']}"}]}
            if name == "fail_tool":
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": "boom"}],
                }
        raise ValueError(f"Unexpected MCP method: {method}")

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self.notifications.append(method)

    async def close(self) -> None:
        self.closed = True


async def test_subagent_delegation_and_isolation(tmp_path: Path) -> None:
    model = MockModel(
        [
            # Parent turn 1: delegate subtask
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="p1",
                        name="delegate_task",
                        arguments={"task": "Create sub.txt with 'from_child'"},
                    )
                ]
            ),
            # Child turn 1: write_file
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "sub.txt", "content": "from_child"},
                    )
                ]
            ),
            # Child turn 2: finish
            LLMResponse(content="Wrote sub.txt."),
            # Parent turn 2: finish
            LLMResponse(content="Parent done."),
        ]
    )
    harness = BaseHarness(model=model, cwd=tmp_path)
    final_text, state = await harness.run("Delegate file creation")

    assert final_text == "Parent done."
    assert (tmp_path / "sub.txt").read_text(encoding="utf-8") == "from_child"
    assert state.turn_count == 2
    assert state.tool_history[0]["name"] == "delegate_task"


async def test_subagent_readonly_enforces_plan_mode(tmp_path: Path) -> None:
    model = MockModel(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="p1",
                        name="delegate_task",
                        arguments={"task": "Try writing", "read_only": True},
                    )
                ]
            ),
            # Child tries to mutate in read_only mode -> blocked by SafetyPolicy(PLAN)
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "blocked.txt", "content": "nope"},
                    )
                ]
            ),
            LLMResponse(content="Write was blocked as expected."),
            LLMResponse(content="Parent complete."),
        ]
    )
    harness = BaseHarness(model=model, cwd=tmp_path)
    final_text, _ = await harness.run("Run read-only subagent")

    assert final_text == "Parent complete."
    assert not (tmp_path / "blocked.txt").exists()


def test_subagent_recursion_depth_cap(tmp_path: Path) -> None:
    model = MockModel([])
    root = BaseHarness(model=model, cwd=tmp_path, subagent_depth=0, max_subagent_depth=2)
    leaf = BaseHarness(model=model, cwd=tmp_path, subagent_depth=2, max_subagent_depth=2)

    assert root.tools.get("delegate_task") is not None
    assert leaf.tools.get("delegate_task") is None


async def test_mcp_client_discovery_registration_and_execution(tmp_path: Path) -> None:
    transport = _InMemoryMCPTransport()
    client = MCPClient(name="demo", transport=transport)
    tools = await client.connect()
    assert len(tools) == 2
    assert client.server_info == {"name": "mem-mcp"}
    assert "notifications/initialized" in transport.notifications

    registry = create_default_registry(tmp_path)
    names = client.register_tools(registry)
    assert names == ["demo__echo", "demo__fail_tool"]
    assert registry.is_read_only("demo__echo") is True
    assert registry.is_read_only("demo__fail_tool") is False

    # Run through BaseHarness
    model = MockModel(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="m1", name="demo__echo", arguments={"text": "hello mcp"})
                ]
            ),
            LLMResponse(content="MCP echoed."),
        ]
    )
    harness = BaseHarness(model=model, tools=registry, cwd=tmp_path)
    final_text, _ = await harness.run("Call MCP echo")
    assert final_text == "MCP echoed."

    with pytest.raises(RuntimeError, match="boom"):
        await registry.execute("demo__fail_tool", {})

    await client.close()
    assert transport.closed is True


async def test_mcp_stdio_transport_roundtrip(tmp_path: Path) -> None:
    server_script = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg:\n"
        "        continue\n"
        "    m = msg['method']\n"
        "    if m == 'initialize':\n"
        "        res = {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'stdio-mock'}}\n"
        "    elif m == 'tools/list':\n"
        "        res = {'tools': [{'name': 'ping', 'description': 'Ping', 'inputSchema': {'type': 'object', 'properties': {}}}]}\n"
        "    elif m == 'tools/call':\n"
        "        res = {'content': [{'type': 'text', 'text': 'pong'}]}\n"
        "    else:\n"
        "        res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )
    client = MCPClient.from_stdio(
        MCPServerConfig(name="mock", command=sys.executable, args=["-c", server_script])
    )
    try:
        discovered = await client.connect()
        assert [t["name"] for t in discovered] == ["ping"]
        reg = create_default_registry(tmp_path)
        client.register_tools(reg)
        out = await reg.execute("mock__ping", {})
        assert out == "pong"
    finally:
        await client.close()
