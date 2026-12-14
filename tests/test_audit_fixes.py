"""Fixes found by auditing real agent transcripts (no network)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from harness.base import BaseHarness
from harness.llm import MockModel, OpenAIModel
from harness.middleware import MiddlewareHaltError, StuckDetectorMiddleware
from harness.prompt import WORKFLOW_GUIDE, environment_note, python_command
from harness.tools import create_default_registry
from harness.types import INVALID_ARGS_KEY, HarnessState, LLMResponse, Message, Role, ToolCall


async def test_stuck_detector_ignores_repeated_command_with_changing_output() -> None:
    mw = StuckDetectorMiddleware(warn_after=2, halt_after=3)
    state = HarnessState()
    call = ToolCall(name="bash", arguments={"cmd": "pytest -q"})
    for i in range(10):  # same command, different result each time: normal fix-and-retest loop
        out = await mw.after_tool(call, f"{i} failed", state)
        assert "WARNING" not in out


async def test_stuck_detector_halts_on_identical_call_and_result() -> None:
    mw = StuckDetectorMiddleware(warn_after=2, halt_after=3)
    state = HarnessState()
    call = ToolCall(name="bash", arguments={"cmd": "ls"})
    await mw.after_tool(call, "same", state)
    assert "WARNING" in await mw.after_tool(call, "same", state)
    with pytest.raises(MiddlewareHaltError):
        await mw.after_tool(call, "same", state)


async def test_stuck_detector_resets_when_result_changes() -> None:
    mw = StuckDetectorMiddleware(warn_after=2, halt_after=3)
    state = HarnessState()
    call = ToolCall(name="bash", arguments={"cmd": "ls"})
    await mw.after_tool(call, "a", state)
    await mw.after_tool(call, "a", state)
    await mw.after_tool(call, "b", state)  # progress: counter restarts
    await mw.after_tool(call, "b", state)
    with pytest.raises(MiddlewareHaltError):
        await mw.after_tool(call, "b", state)


def test_system_prompt_has_environment_and_workflow(tmp_path: Path) -> None:
    prompt = BaseHarness(model=MockModel([]), cwd=tmp_path).build_system_prompt(
        HarnessState(cwd=str(tmp_path))
    )
    assert str(tmp_path) in prompt
    assert python_command() in prompt
    assert WORKFLOW_GUIDE in prompt
    assert "Never repeat an identical failing command" in prompt
    assert environment_note(tmp_path) in prompt


class _FakeCompletions:
    def __init__(self, raw_arguments: str) -> None:
        self.raw = raw_arguments

    async def create(self, **kwargs):
        call = SimpleNamespace(id="c1", function=SimpleNamespace(name="bash", arguments=self.raw))
        msg = SimpleNamespace(content=None, tool_calls=[call])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )


def _openai_with(raw_arguments: str) -> OpenAIModel:
    model = OpenAIModel(model_name="m", api_key="k")
    model._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions(raw_arguments)))
    return model


@pytest.mark.parametrize("raw", ['{"cmd": "ls', "not json", "[1, 2]", '"str"'])
async def test_openai_adapter_survives_malformed_tool_arguments(raw: str) -> None:
    resp = await _openai_with(raw).complete([Message(role=Role.USER, content="x")], [])
    assert resp.tool_calls[0].arguments == {INVALID_ARGS_KEY: raw}


async def test_openai_adapter_parses_valid_arguments() -> None:
    resp = await _openai_with('{"cmd": "ls"}').complete([Message(role=Role.USER, content="x")], [])
    assert resp.tool_calls[0].arguments == {"cmd": "ls"}
    empty = await _openai_with("").complete([Message(role=Role.USER, content="x")], [])
    assert empty.tool_calls[0].arguments == {}


async def test_malformed_arguments_become_recoverable_tool_error(tmp_path: Path) -> None:
    model = MockModel(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="t", name="bash", arguments={INVALID_ARGS_KEY: '{"cmd": "ls'})]
            ),
            LLMResponse(tool_calls=[ToolCall(id="t2", name="bash", arguments={"cmd": "echo ok"})]),
            LLMResponse(content="done"),
        ]
    )
    harness = BaseHarness(model=model, cwd=tmp_path)
    final, _ = await harness.run("go")
    assert final == "done"
    tool_msgs = [m.content for m in model.calls[-1][0] if m.role == Role.TOOL]
    assert "not valid JSON" in tool_msgs[0] and "cmd (required)" in tool_msgs[0]
    assert "ok" in tool_msgs[1]


async def test_tool_descriptions_warn_about_line_prefix(tmp_path: Path) -> None:
    schemas = {s["name"]: s["description"] for s in create_default_registry(tmp_path).schemas()}
    assert "not part of the file" in schemas["read_file"]
    assert "unique" in schemas["search_replace"]


def test_prune_tool_results_shrinks_only_old_large_outputs() -> None:
    from harness.pruning import PRUNE_MARKER, prune_tool_results

    big = "x" * 5_000
    msgs = [Message(role=Role.USER, content="task")]
    for i in range(10):
        msgs.append(Message(role=Role.TOOL, content=big, tool_call_id=str(i), name="read_file"))
    msgs.append(Message(role=Role.TOOL, content="small", tool_call_id="s", name="bash"))
    pruned = prune_tool_results(msgs, keep_recent=3)

    tools = [m for m in pruned if m.role == Role.TOOL]
    assert all(PRUNE_MARKER in m.content for m in tools[:8])  # old + large -> pruned
    assert all(len(m.content) < 600 for m in tools[:8])
    assert tools[-1].content == "small"  # recent + small untouched
    assert tools[-2].content == big  # recent large kept intact
    assert msgs[1].content == big  # input not mutated
    assert prune_tool_results(pruned, keep_recent=3) == pruned  # idempotent


async def test_self_check_sends_unverified_edits_back_once(tmp_path: Path) -> None:
    from harness.base import SELF_CHECK_FEEDBACK

    edit = ToolCall(id="w", name="write_file", arguments={"path": "a.py", "content": "x = 1\n"})
    run = ToolCall(id="b", name="bash", arguments={"cmd": "echo checked"})
    model = MockModel(
        [
            LLMResponse(tool_calls=[edit]),
            LLMResponse(content="done"),  # tries to finish without running anything
            LLMResponse(tool_calls=[run]),
            LLMResponse(content="done and checked"),
        ]
    )
    harness = BaseHarness(model=model, cwd=tmp_path, self_check=True)
    final, _ = await harness.run("make a.py")
    assert final == "done and checked"
    seen = [m.content for m in model.calls[2][0] if m.role == Role.USER]
    assert SELF_CHECK_FEEDBACK in seen


async def test_self_check_is_off_by_default_and_skips_checked_runs(tmp_path: Path) -> None:
    edit = ToolCall(id="w", name="write_file", arguments={"path": "a.py", "content": "x = 1\n"})
    off = MockModel([LLMResponse(tool_calls=[edit]), LLMResponse(content="done")])
    final, _ = await BaseHarness(model=off, cwd=tmp_path).run("t")
    assert final == "done" and len(off.calls) == 2

    run = ToolCall(id="b", name="bash", arguments={"cmd": "true"})
    ok = MockModel(
        [LLMResponse(tool_calls=[edit]), LLMResponse(tool_calls=[run]), LLMResponse(content="ok")]
    )
    final, _ = await BaseHarness(model=ok, cwd=tmp_path, self_check=True).run("t")
    assert final == "ok" and len(ok.calls) == 3  # edited then ran something: no nudge


def test_harness_class_registry() -> None:
    from harness.variants import (
        register_harness_class,
        registered_harness_classes,
        resolve_harness_class,
    )

    @register_harness_class
    class Evolved(BaseHarness):
        def build_system_prompt(self, state: HarnessState) -> str:
            return super().build_system_prompt(state) + "\nEVOLVED"

    assert resolve_harness_class("Evolved") is Evolved
    assert "BaseHarness" in registered_harness_classes()
    with pytest.raises(ValueError, match="Unknown harness_class 'nope'"):
        resolve_harness_class("nope")
    with pytest.raises(TypeError):
        register_harness_class(dict)  # type: ignore[arg-type]


async def test_server_selects_registered_harness_class(tmp_path: Path) -> None:
    import httpx

    from harness.server import create_app
    from harness.storage import SessionStore
    from harness.variants import register_harness_class

    @register_harness_class
    class ServerEvolved(BaseHarness):
        built = 0

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            type(self).built += 1

    app = create_app(
        store=SessionStore(tmp_path / "s.db"), model_factory=lambda: MockModel([LLMResponse(content="hi")])
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        bad = await client.post("/sessions", json={"cwd": str(tmp_path), "harness_class": "Missing"})
        assert bad.status_code == 400 and "Registered:" in bad.text
        ok = await client.post(
            "/sessions", json={"cwd": str(tmp_path), "harness_class": "ServerEvolved"}
        )
        assert ok.status_code == 200
        sid = ok.json()["session_id"]
        async with client.stream("POST", f"/sessions/{sid}/run", json={"task": "hi"}) as resp:
            assert resp.status_code == 200
            async for _ in resp.aiter_lines():
                pass
    assert ServerEvolved.built == 1


async def test_todo_write_tool_updates_state_and_validates(tmp_path: Path) -> None:
    model = MockModel(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="todo_write",
                        arguments={
                            "todos": [
                                {"content": "read spec", "status": "completed"},
                                {"content": "write code", "status": "in_progress"},
                            ]
                        },
                    ),
                    ToolCall(
                        id="t2",
                        name="todo_write",
                        arguments={
                            "todos": [
                                {"content": "a", "status": "in_progress"},
                                {"content": "b", "status": "in_progress"},
                            ]
                        },
                    ),
                ]
            ),
            LLMResponse(content="done"),
        ]
    )
    harness = BaseHarness(model=model, cwd=tmp_path)
    await harness.run("plan it")
    tool_msgs = [m.content for m in model.calls[-1][0] if m.role == Role.TOOL]
    assert "(1/2 done)" in tool_msgs[0] and "[x] read spec" in tool_msgs[0] and "[~] write code" in tool_msgs[0]
    assert "At most one todo" in tool_msgs[1]
    assert [t["content"] for t in harness.state.metadata["todos"]] == ["read spec", "write code"]
