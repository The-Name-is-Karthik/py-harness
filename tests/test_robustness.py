"""Tests for retry, tool-argument ergonomics, truncation and token budget (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.base import BaseHarness
from harness.llm import MockModel
from harness.middleware import TokenBudgetMiddleware, default_middlewares
from harness.retry import RetryingModel, is_transient_error
from harness.tools import create_default_registry
from harness.types import EventType, LLMResponse, ToolCall


class _Flaky:
    def __init__(self, failures: int, message: str) -> None:
        self.failures, self.message, self.calls = failures, message, 0

    async def complete(self, messages, tools):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError(self.message)
        return LLMResponse(content="ok")


async def test_retry_recovers_from_transient_errors() -> None:
    flaky = _Flaky(2, "503 UNAVAILABLE: high demand")
    resp = await RetryingModel(flaky, base_delay=0.0).complete([], [])
    assert resp.content == "ok" and flaky.calls == 3


async def test_retry_gives_up_after_limit_and_skips_permanent_errors() -> None:
    always = _Flaky(99, "429 rate limit")
    with pytest.raises(RuntimeError):
        await RetryingModel(always, retries=2, base_delay=0.0).complete([], [])
    assert always.calls == 3
    bad = _Flaky(99, "invalid api key")
    with pytest.raises(RuntimeError):
        await RetryingModel(bad, base_delay=0.0).complete([], [])
    assert bad.calls == 1
    assert is_transient_error(RuntimeError("Model is overloaded"))


async def test_tool_alias_command_maps_to_cmd(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    out = await registry.execute("bash", {"command": "echo hi"})
    assert "hi" in out


async def test_tool_alias_file_path_and_old_new_string(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    await registry.execute("write_file", {"file_path": "a.txt", "content": "hello world"})
    await registry.execute(
        "search_replace", {"file_path": "a.txt", "old_string": "world", "new_string": "there"}
    )
    assert (tmp_path / "a.txt").read_text() == "hello there"


async def test_validation_error_lists_expected_parameters(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    with pytest.raises(ValueError) as ei:
        await registry.execute("bash", {"script": "ls"})
    msg = str(ei.value)
    assert "cmd (required)" in msg and "script" in msg and "Invalid arguments for 'bash'" in msg


async def test_alias_never_overrides_real_parameter(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    out = await registry.execute("bash", {"cmd": "echo real", "command": "echo alias"})
    assert "real" in out and "alias" not in out


async def test_generic_tool_output_truncated() -> None:
    from pydantic import BaseModel

    from harness.tools import MAX_OUTPUT_CHARS, ToolRegistry

    class A(BaseModel):
        pass

    reg = ToolRegistry()
    reg.register("big", "big output", A, lambda: "x" * (MAX_OUTPUT_CHARS + 500), is_read_only=True)
    out = await reg.execute("big", {})
    assert len(out) < MAX_OUTPUT_CHARS + 100 and "truncated 500 chars" in out


async def test_token_budget_halts_run(tmp_path: Path) -> None:
    model = MockModel(
        [
            LLMResponse(
                tool_calls=[ToolCall(name="bash", arguments={"cmd": "echo a"})],
                input_tokens=600,
                output_tokens=500,
            ),
            LLMResponse(content="never reached"),
        ]
    )
    harness = BaseHarness(
        model=model, cwd=tmp_path, middlewares=[TokenBudgetMiddleware(max_tokens=1000)]
    )
    events = [e async for e in harness.run_stream("go")]
    assert events[-1].type == EventType.DONE
    assert events[-1].data["reason"] == "middleware_halt"
    assert "Token budget" in harness.state.errors[-1]


def test_default_middlewares_stack() -> None:
    stack = default_middlewares(MockModel([]))
    assert [type(m).__name__ for m in stack] == [
        "TurnLimitMiddleware",
        "CostCapMiddleware",
        "TokenBudgetMiddleware",
        "StuckDetectorMiddleware",
        "ToolResultPruneMiddleware",
        "AutoCompactMiddleware",
    ]


def test_create_model_nvidia_uses_nim_endpoint(monkeypatch) -> None:
    from harness.llm import NVIDIA_BASE_URL, NVIDIA_DEFAULT_MODEL, OpenAIModel, create_model

    monkeypatch.setenv("NVIDIA_API_KEY", "k-test")
    model = create_model("nvidia")
    assert isinstance(model, OpenAIModel)
    assert model.model_name == NVIDIA_DEFAULT_MODEL
    assert model._base_url == NVIDIA_BASE_URL and model._api_key == "k-test"
    assert create_model("NVIDIA", "other/model").model_name == "other/model"
    with pytest.raises(ValueError, match="nvidia"):
        create_model("nope")


async def test_glob_accepts_absolute_pattern_inside_workspace(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x")
    registry = create_default_registry(tmp_path)
    out = await registry.execute("glob_files", {"pattern": f"{tmp_path}/pkg/*.py"})
    assert out == "pkg/a.py"


async def test_glob_rejects_outside_and_dotdot_patterns(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    with pytest.raises(ValueError, match="outside the workspace"):
        await registry.execute("glob_files", {"pattern": "/etc/*"})
    with pytest.raises(ValueError, match=r"'\.\.'"):
        await registry.execute("glob_files", {"pattern": "../*"})
