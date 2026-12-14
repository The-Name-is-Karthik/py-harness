"""Undo of write_file / search_replace edits (no network)."""

from __future__ import annotations

from pathlib import Path

import httpx

from harness.base import BaseHarness
from harness.llm import MockModel
from harness.server import create_app
from harness.storage import SessionStore
from harness.types import LLMResponse, ToolCall


def _call(i: str, name: str, **args: str) -> ToolCall:
    return ToolCall(id=i, name=name, arguments=args)


async def test_undo_restores_edited_and_removes_created_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("original\n")
    model = MockModel(
        [
            LLMResponse(
                tool_calls=[
                    _call("1", "write_file", path="a.txt", content="changed\n"),
                    _call("2", "search_replace", path="a.txt", search="changed", replace="again"),
                    _call("3", "write_file", path="sub/new.txt", content="new\n"),
                ]
            ),
            LLMResponse(content="done"),
        ]
    )
    harness = BaseHarness(model=model, cwd=tmp_path)
    await harness.run("edit")
    assert (tmp_path / "a.txt").read_text() == "again\n"

    assert sorted(harness.undo()) == ["a.txt", "sub/new.txt"]
    assert (tmp_path / "a.txt").read_text() == "original\n"  # oldest state, not intermediate
    assert not (tmp_path / "sub" / "new.txt").exists()
    assert harness.undo() == []  # nothing left


async def test_undo_only_reverts_most_recent_run_with_edits(tmp_path: Path) -> None:
    model = MockModel(
        [
            LLMResponse(tool_calls=[_call("1", "write_file", path="f.txt", content="v1")]),
            LLMResponse(content="ok"),
            LLMResponse(tool_calls=[_call("2", "write_file", path="f.txt", content="v2")]),
            LLMResponse(content="ok"),
            LLMResponse(content="just talking"),
        ]
    )
    harness = BaseHarness(model=model, cwd=tmp_path)
    await harness.run("one")
    await harness.run("two")
    await harness.run("no edits")  # empty run must not hide the earlier edit
    assert harness.undo() == ["f.txt"]
    assert (tmp_path / "f.txt").read_text() == "v1"
    assert harness.undo() == ["f.txt"]
    assert not (tmp_path / "f.txt").exists()


async def test_denied_edit_is_not_snapshotted_and_undo_endpoint(tmp_path: Path) -> None:
    model = MockModel(
        [
            LLMResponse(tool_calls=[_call("1", "write_file", path="x.txt", content="hi")]),
            LLMResponse(content="done"),
        ]
    )
    app = create_app(store=SessionStore(tmp_path / "s.db"), model_factory=lambda: model)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        sid = (
            await client.post("/sessions", json={"cwd": str(tmp_path), "approval_mode": "yolo"})
        ).json()["session_id"]
        async with client.stream("POST", f"/sessions/{sid}/run", json={"task": "t"}) as resp:
            async for _ in resp.aiter_lines():
                pass
        assert (tmp_path / "x.txt").exists()
        undone = await client.post(f"/sessions/{sid}/undo")
        assert undone.json() == {"reverted": ["x.txt"]}
        assert not (tmp_path / "x.txt").exists()
        assert (await client.post("/sessions/nope/undo")).status_code == 404
