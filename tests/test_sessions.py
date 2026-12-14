"""Multi-turn conversations, resume after restart, cancel, and per-run limits (no network)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from harness.base import BaseHarness
from harness.llm import MockModel
from harness.middleware import TurnLimitMiddleware
from harness.server import create_app
from harness.storage import SessionStore
from harness.types import EventType, LLMResponse, Message, Role, ToolCall


async def test_history_carries_across_runs(tmp_path: Path) -> None:
    model = MockModel([LLMResponse(content="first"), LLMResponse(content="second")])
    h = BaseHarness(model=model, cwd=tmp_path)
    await h.run("remember the number 42")
    await h.run("what number?")
    seen = [m.content for m in model.calls[1][0]]
    assert "remember the number 42" in seen and "first" in seen and "what number?" in seen
    assert sum(m.role == Role.SYSTEM for m in model.calls[1][0]) == 1


async def test_max_turns_is_per_run_not_per_session(tmp_path: Path) -> None:
    model = MockModel([LLMResponse(content=str(i)) for i in range(6)])
    h = BaseHarness(model=model, cwd=tmp_path, max_turns=2, middlewares=[TurnLimitMiddleware(2)])
    for _ in range(4):
        events = [e async for e in h.run_stream("go")]
        assert events[-1].type == EventType.DONE
        assert "reason" not in events[-1].data
    assert h.state.turn_count == 4


async def test_dangling_tool_calls_are_closed_on_next_run(tmp_path: Path) -> None:
    model = MockModel([LLMResponse(content="ok")])
    h = BaseHarness(model=model, cwd=tmp_path)
    h.messages = [
        Message(role=Role.SYSTEM, content="s"),
        Message(role=Role.USER, content="u"),
        Message(role=Role.ASSISTANT, tool_calls=[ToolCall(id="t1", name="bash", arguments={})]),
    ]
    await h.run("continue")
    sent = model.calls[0][0]
    tool_msgs = [m for m in sent if m.role == Role.TOOL]
    assert len(tool_msgs) == 1 and tool_msgs[0].tool_call_id == "t1"


def test_storage_roundtrips_messages(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.db")
    store.create_session("s1")
    msgs = [
        Message(role=Role.USER, content="hi"),
        Message(role=Role.ASSISTANT, content="", tool_calls=[ToolCall(id="a", name="bash", arguments={"cmd": "ls"})]),
        Message(role=Role.TOOL, content="out", tool_call_id="a", name="bash"),
    ]
    store.save_messages("s1", msgs)
    store.save_messages("s1", msgs[:2])
    loaded = store.load_messages("s1")
    assert [m.role for m in loaded] == [Role.USER, Role.ASSISTANT]
    assert loaded[1].tool_calls[0].arguments == {"cmd": "ls"}
    assert store.load_messages("nope") == []


async def _run(client: httpx.AsyncClient, sid: str, task: str) -> list[str]:
    events: list[str] = []
    async with client.stream("POST", f"/sessions/{sid}/run", json={"task": task}) as r:
        assert r.status_code == 200
        async for line in r.aiter_lines():
            if line.startswith("event: "):
                events.append(line[7:].strip())
    return events


async def test_server_session_is_multi_turn_and_resumes_after_restart(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.db")
    models: list[MockModel] = []

    def factory() -> MockModel:
        m = MockModel([LLMResponse(content="A1"), LLMResponse(content="A2")])
        models.append(m)
        return m

    app1 = create_app(store=store, model_factory=factory)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app1), base_url="http://t") as c:
        sid = (await c.post("/sessions", json={"cwd": str(tmp_path), "approval_mode": "yolo"})).json()["session_id"]
        assert "done" in await _run(c, sid, "Q1")
        assert "done" in await _run(c, sid, "Q2")
    assert len(models) == 1  # one harness for the whole session
    second_call = [m.content for m in models[0].calls[1][0]]
    assert "Q1" in second_call and "A1" in second_call

    # "restart": brand-new app + same database
    app2 = create_app(store=store, model_factory=factory)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://t") as c:
        built_before = len(models)
        await _run(c, sid, "Q3")
    resumed = models[built_before].calls[0][0]
    texts = [m.content for m in resumed]
    assert "Q1" in texts and "A2" in texts and "Q3" in texts


async def test_cancel_and_conflict(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.db")
    gate = asyncio.Event()

    class Slow:
        async def complete(self, messages, tools):
            await gate.wait()
            return LLMResponse(content="late")

    app = create_app(store=store, model_factory=lambda: Slow())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        sid = (await c.post("/sessions", json={"cwd": str(tmp_path), "approval_mode": "yolo"})).json()["session_id"]
        assert (await c.post(f"/sessions/{sid}/cancel")).status_code == 409  # nothing running

        events: list[str] = []

        async def consume() -> None:
            events.extend(await _run(c, sid, "slow"))

        consumer = asyncio.create_task(consume())
        await asyncio.sleep(0.2)
        r = await c.post(f"/sessions/{sid}/run", json={"task": "again"})
        assert r.status_code == 409  # already running
        assert (await c.post(f"/sessions/{sid}/cancel")).json() == {"status": "cancelling"}
        await asyncio.wait_for(consumer, timeout=5)
        assert "error" in events
        assert store.get_session(sid)["status"] == "cancelled"


def test_chat_repl_local_keeps_history(tmp_path: Path, monkeypatch) -> None:
    from typer.testing import CliRunner

    from cli import main as cli_main

    model = MockModel([LLMResponse(content="reply-one"), LLMResponse(content="reply-two")])
    monkeypatch.setattr(cli_main, "create_model", lambda provider, name: model)
    result = CliRunner().invoke(
        cli_main.app,
        ["chat", "--local", "--mode", "yolo", "--cwd", str(tmp_path)],
        input="first question\nsecond question\n/exit\n",
    )
    assert result.exit_code == 0, result.output
    assert "reply-one" in result.output and "reply-two" in result.output
    second_call = [m.content for m in model.calls[1][0]]
    assert "first question" in second_call and "reply-one" in second_call
