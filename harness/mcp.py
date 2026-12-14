"""Framework-free Model Context Protocol (MCP) stdio client and ToolRegistry adapter."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, create_model

from harness.tools import ToolRegistry

MCP_PROTOCOL_VERSION = "2024-11-05"

_JSON_TYPE_MAP: dict[str, type[Any]] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


@runtime_checkable
class MCPTransport(Protocol):
    """Transport abstraction for JSON-RPC 2.0 communication with an MCP server."""

    async def start(self) -> None:
        """Open the underlying transport connection."""
        ...

    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send a JSON-RPC request and return the `result` object."""
        ...

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Send a JSON-RPC notification (no response expected)."""
        ...

    async def close(self) -> None:
        """Close the transport cleanly."""
        ...


@dataclass(slots=True)
class MCPServerConfig:
    """Configuration for launching a local stdio MCP server."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None


class StdioMCPTransport:
    """Line-delimited JSON-RPC 2.0 transport over subprocess stdin/stdout."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._proc: asyncio.subprocess.Process | None = None
        self._next_id = 0
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        """Spawn the MCP server subprocess."""
        if self._proc is not None:
            return
        self._proc = await asyncio.create_subprocess_exec(
            self.config.command,
            *self.config.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self.config.env,
            cwd=self.config.cwd,
        )

    async def _send_line(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("MCP transport is not started.")
        data = (json.dumps(payload) + "\n").encode("utf-8")
        self._proc.stdin.write(data)
        await self._proc.stdin.drain()

    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send a JSON-RPC 2.0 request and await the matching response."""
        async with self._lock:
            if self._proc is None or self._proc.stdout is None:
                raise RuntimeError("MCP transport is not started.")
            self._next_id += 1
            req_id = self._next_id
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = params
            await self._send_line(payload)

            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    raise EOFError(f"MCP server '{self.config.name}' closed stdout unexpectedly.")
                msg = json.loads(line.decode("utf-8"))
                if msg.get("id") != req_id:
                    continue
                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    raise RuntimeError(f"MCP error ({err.get('code')}): {err.get('message')}")
                return dict(msg.get("result") or {})

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Send a JSON-RPC 2.0 notification."""
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        await self._send_line(payload)

    async def close(self) -> None:
        """Terminate the MCP server subprocess if still running."""
        if self._proc is None:
            return
        if self._proc.stdin is not None and not self._proc.stdin.is_closing():
            self._proc.stdin.close()
        if self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3.0)
            except TimeoutError:
                self._proc.kill()
                await self._proc.wait()
        self._proc = None


class _MCPBaseArgs(BaseModel):
    model_config = ConfigDict(extra="allow")


def _schema_to_args_model(tool_name: str, input_schema: dict[str, Any]) -> type[BaseModel]:
    """Build a Pydantic BaseModel from an MCP JSON Schema object."""
    props = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))
    fields: dict[str, Any] = {}
    for prop_name, prop_spec in props.items():
        if not isinstance(prop_spec, dict):
            continue
        py_type = _JSON_TYPE_MAP.get(str(prop_spec.get("type", "")), Any)
        desc = str(prop_spec.get("description", ""))
        if prop_name in required:
            fields[prop_name] = (py_type, Field(description=desc))
        else:
            fields[prop_name] = (py_type | None, Field(default=None, description=desc))
    safe_name = "".join(ch if ch.isalnum() else "_" for ch in tool_name)
    return create_model(f"MCPArgs_{safe_name}", __base__=_MCPBaseArgs, **fields)


class MCPClient:
    """High-level MCP client that discovers tools and registers them in ToolRegistry."""

    def __init__(self, name: str, transport: MCPTransport) -> None:
        self.name = name
        self.transport = transport
        self.server_info: dict[str, Any] = {}
        self.tools: list[dict[str, Any]] = []

    @classmethod
    def from_stdio(cls, config: MCPServerConfig) -> MCPClient:
        """Create an MCPClient backed by StdioMCPTransport."""
        return cls(name=config.name, transport=StdioMCPTransport(config))

    async def connect(self) -> list[dict[str, Any]]:
        """Start transport, perform MCP initialize handshake, and list tools."""
        await self.transport.start()
        init_result = await self.transport.request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "py-harness", "version": "0.1.0"},
            },
        )
        self.server_info = dict(init_result.get("serverInfo") or {})
        await self.transport.notify("notifications/initialized")
        list_result = await self.transport.request("tools/list")
        self.tools = list(list_result.get("tools") or [])
        return self.tools

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Invoke an MCP tool and normalize its text content."""
        result = await self.transport.request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
        )
        blocks = result.get("content") or []
        parts: list[str] = []
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                parts.append(json.dumps(block))
        text = "\n".join(parts) if parts else "(empty MCP tool result)"
        if result.get("isError"):
            raise RuntimeError(f"MCP tool '{tool_name}' returned error: {text}")
        return text

    def register_tools(
        self,
        registry: ToolRegistry,
        *,
        prefix: str | None = None,
    ) -> list[str]:
        """Register all discovered MCP tools into a ToolRegistry."""
        registered: list[str] = []
        ns = self.name if prefix is None else prefix
        for tool_def in self.tools:
            remote_name = str(tool_def["name"])
            local_name = f"{ns}__{remote_name}" if ns else remote_name
            description = str(tool_def.get("description", f"MCP tool {remote_name}"))
            input_schema = dict(tool_def.get("inputSchema") or {})
            args_model = _schema_to_args_model(local_name, input_schema)
            annotations = tool_def.get("annotations") or {}
            is_read_only = bool(annotations.get("readOnlyHint", False))

            async def _invoke(
                _remote: str = remote_name,
                **kwargs: Any,
            ) -> str:
                cleaned = {k: v for k, v in kwargs.items() if v is not None}
                return await self.call_tool(_remote, cleaned)

            registry.register(
                local_name,
                description,
                args_model,
                _invoke,
                is_read_only=is_read_only,
            )
            registered.append(local_name)
        return registered

    async def close(self) -> None:
        """Close the underlying MCP transport."""
        await self.transport.close()
