"""Integration tests for Phase 3: SQLite storage, FastAPI SSE server, and /approve."""

from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path

import httpx
import uvicorn
from typer.testing import CliRunner

from cli.main import app as cli_app
from harness.llm import MockModel
from harness.server import create_app
from harness.storage import SessionStore
from harness.types import LLMResponse, ToolCall


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def test_session_creation_sse_and_sqlite_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    work_dir = tmp_path / "workspace"
    work_dir.mkdir()
    store = SessionStore(db_path)

    def make_model() -> MockModel:
        return MockModel(
            [
                LLMResponse(
                    content="Creating file",
                    tool_calls=[
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "hello.txt", "content": "world"},
                        )
                    ],
                    cost_usd=0.012,
                ),
                LLMResponse(content="Done!", cost_usd=0.008),
            ]
        )

    app = create_app(store=store, model_factory=make_model)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        create_resp = await client.post(
            "/sessions",
            json={"cwd": str(work_dir), "approval_mode": "yolo"},
        )
        assert create_resp.status_code == 200
        sid = create_resp.json()["session_id"]

        seen_events: list[str] = []
        async with client.stream(
            "POST",
            f"/sessions/{sid}/run",
            json={"task": "create hello.txt"},
        ) as stream:
            assert stream.status_code == 200
            async for line in stream.aiter_lines():
                if line.startswith("event: "):
                    seen_events.append(line[len("event: ") :].strip())

        assert "turn_start" in seen_events
        assert "tool_start" in seen_events
        assert "tool_end" in seen_events
        assert seen_events[-1] == "done"
        assert (work_dir / "hello.txt").read_text(encoding="utf-8") == "world"

        get_resp = await client.get(f"/sessions/{sid}")
        assert get_resp.status_code == 200
        session_data = get_resp.json()
        assert session_data["status"] == "completed"
        assert abs(session_data["total_cost_usd"] - 0.020) < 1e-6
        assert len(session_data["events"]) == len(seen_events)

    jsonl = store.export_jsonl(sid, tmp_path / "digest.jsonl")
    lines = [json.loads(line) for line in jsonl.strip().splitlines()]
    assert lines[0]["kind"] == "session"
    assert lines[0]["id"] == sid
    assert any(item["kind"] == "event" and item["type"] == "done" for item in lines[1:])


async def test_interactive_approve_and_deny_handshake(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions.db")
    work_dir = tmp_path / "ws"
    work_dir.mkdir()

    def make_model() -> MockModel:
        return MockModel(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="a1",
                            name="write_file",
                            arguments={"path": "approved.txt", "content": "yes"},
                        )
                    ]
                ),
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="a2",
                            name="write_file",
                            arguments={"path": "denied.txt", "content": "no"},
                        )
                    ]
                ),
                LLMResponse(content="Finished handshake."),
            ]
        )

    app = create_app(store=store, model_factory=make_model)
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)

    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=10.0) as client:
            create_resp = await client.post(
                "/sessions",
                json={"cwd": str(work_dir), "approval_mode": "default"},
            )
            sid = create_resp.json()["session_id"]

            approval_count = 0
            current_event = ""
            async with client.stream(
                "POST",
                f"/sessions/{sid}/run",
                json={"task": "write two files"},
            ) as stream:
                async for line in stream.aiter_lines():
                    if line.startswith("event: "):
                        current_event = line[len("event: ") :].strip()
                    elif line.startswith("data: "):
                        payload = json.loads(line[len("data: ") :])
                        if current_event == "approval_required" and payload["data"].get("pending"):
                            approval_count += 1
                            approve_decision = approval_count == 1
                            app_resp = await client.post(
                                f"/sessions/{sid}/approve",
                                json={"approved": approve_decision},
                            )
                            assert app_resp.status_code == 200
                            assert app_resp.json()["approved"] is approve_decision

            assert approval_count == 2
            assert (work_dir / "approved.txt").read_text(encoding="utf-8") == "yes"
            assert not (work_dir / "denied.txt").exists()
    finally:
        server.should_exit = True
        await server_task


def test_cli_help_commands() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["--help"])
    assert res.exit_code == 0
    assert "serve" in res.output
    assert "run" in res.output
