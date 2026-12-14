"""Token streaming through the harness loop and the OpenAI adapter (no network)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from harness.base import BaseHarness
from harness.llm import MockModel, OpenAIModel
from harness.retry import RetryingModel
from harness.types import EventType, LLMResponse, Message, Role, ToolCall


async def test_streamed_deltas_replace_the_single_text_event(tmp_path: Path) -> None:
    text = "Hello there, this is a streamed answer."
    model = MockModel([LLMResponse(content=text)])
    harness = BaseHarness(model=model, cwd=tmp_path, stream_text=True)
    events = [e async for e in harness.run_stream("hi")]

    deltas = [e for e in events if e.type == EventType.TEXT_DELTA]
    assert len(deltas) > 1 and all(e.data["delta"] for e in deltas)
    assert "".join(e.data["text"] for e in deltas) == text
    assert events[-1].type == EventType.DONE and events[-1].data["final_text"] == text
    assert harness.messages[-1].content == text


async def test_streaming_off_keeps_single_event_and_run_returns_text(tmp_path: Path) -> None:
    harness = BaseHarness(model=MockModel([LLMResponse(content="whole")]), cwd=tmp_path)
    events = [e async for e in harness.run_stream("hi")]
    deltas = [e for e in events if e.type == EventType.TEXT_DELTA]
    assert [e.data for e in deltas] == [{"text": "whole"}]

    streaming = BaseHarness(
        model=MockModel([LLMResponse(content="streamed text")]), cwd=tmp_path, stream_text=True
    )
    final, _ = await streaming.run("hi")
    assert final == "streamed text"


async def test_streaming_with_tool_calls_and_model_without_streaming(tmp_path: Path) -> None:
    class PlainModel:  # no complete_streaming: must fall back silently
        def __init__(self) -> None:
            self.inner = MockModel([LLMResponse(content="plain")])

        async def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> LLMResponse:
            return await self.inner.complete(messages, tools)

    harness = BaseHarness(model=PlainModel(), cwd=tmp_path, stream_text=True)
    events = [e async for e in harness.run_stream("hi")]
    assert [e.data for e in events if e.type == EventType.TEXT_DELTA] == [{"text": "plain"}]

    call = ToolCall(id="t", name="bash", arguments={"cmd": "echo hi"})
    model = MockModel([LLMResponse(content="running now", tool_calls=[call]), LLMResponse(content="ok")])
    events = [e async for e in BaseHarness(model=model, cwd=tmp_path, stream_text=True).run_stream("x")]
    kinds = [e.type for e in events]
    assert kinds.index(EventType.TEXT_DELTA) < kinds.index(EventType.TOOL_START)
    assert events[-1].data["final_text"] == "ok"


def _chunk(content: str | None = None, tool: Any = None, finish: str | None = None, usage: Any = None):
    delta = SimpleNamespace(content=content, tool_calls=tool)
    choices = [SimpleNamespace(delta=delta, finish_reason=finish)] if usage is None else []
    return SimpleNamespace(choices=choices, usage=usage)


def _tool_delta(index: int, id_: str | None, name: str | None, args: str) -> Any:
    fn = SimpleNamespace(name=name, arguments=args)
    return [SimpleNamespace(index=index, id=id_, function=fn)]


async def test_openai_adapter_assembles_streamed_text_and_tool_calls() -> None:
    chunks = [
        _chunk("Let me "),
        _chunk("check."),
        _chunk(tool=_tool_delta(0, "c1", "bash", '{"cmd": "l')),
        _chunk(tool=_tool_delta(0, None, None, 's"}')),
        _chunk(tool=_tool_delta(1, "c2", "read_file", '{"path": "a"}'), finish="tool_calls"),
        _chunk(usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7)),
    ]

    class Completions:
        async def create(self, **kwargs: Any):
            assert kwargs["stream"] is True

            async def gen():
                for c in chunks:
                    yield c

            return gen()

    model = OpenAIModel(model_name="m", api_key="k")
    model._client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    seen: list[str] = []
    resp = await model.complete_streaming([Message(role=Role.USER, content="x")], [], seen.append)
    assert seen == ["Let me ", "check."]
    assert resp.content == "Let me check."
    assert [(c.id, c.name, c.arguments) for c in resp.tool_calls] == [
        ("c1", "bash", {"cmd": "ls"}),
        ("c2", "read_file", {"path": "a"}),
    ]
    assert (resp.input_tokens, resp.output_tokens, resp.finish_reason) == (11, 7, "tool_calls")


async def test_retrying_model_streams_and_retries_only_before_first_text() -> None:
    class Flaky:
        def __init__(self, fail_after_text: bool) -> None:
            self.n = 0
            self.fail_after_text = fail_after_text

        async def complete(self, messages, tools):
            return LLMResponse(content="plain")

        async def complete_streaming(self, messages, tools, on_text):
            self.n += 1
            if self.n == 1:
                if self.fail_after_text:
                    on_text("partial")
                raise RuntimeError("503 overloaded")
            on_text("full")
            return LLMResponse(content="full")

    ok = RetryingModel(Flaky(False), retries=2, base_delay=0)
    got: list[str] = []
    assert (await ok.complete_streaming([], [], got.append)).content == "full"
    assert got == ["full"]

    broken = RetryingModel(Flaky(True), retries=2, base_delay=0)
    with pytest.raises(RuntimeError):  # text already shown: retrying would duplicate it
        await broken.complete_streaming([], [], lambda _: None)

    class NoStream:
        async def complete(self, messages, tools):
            return LLMResponse(content="plain")

    assert (await RetryingModel(NoStream()).complete_streaming([], [], lambda _: None)).content == "plain"
