"""Files-changed summary and the optional test verifier (no network)."""

from __future__ import annotations

import sys
from pathlib import Path

from harness.base import BaseHarness
from harness.llm import MockModel
from harness.types import EventType, LLMResponse, Role, ToolCall
from harness.verify import VerifiedHarness, detect_test_command


def _write(path: str, content: str) -> LLMResponse:
    return LLMResponse(
        tool_calls=[ToolCall(name="write_file", arguments={"path": path, "content": content})]
    )


async def test_done_event_lists_changed_files_per_run(tmp_path: Path) -> None:
    model = MockModel(
        [_write("a.txt", "1"), _write("sub/b.txt", "2"), LLMResponse(content="done"),
         LLMResponse(content="nothing this time")]
    )
    h = BaseHarness(model=model, cwd=tmp_path)
    first = [e async for e in h.run_stream("write")]
    assert first[-1].type == EventType.DONE
    assert first[-1].data["files_changed"] == ["a.txt", "sub/b.txt"]
    second = [e async for e in h.run_stream("just talk")]
    assert second[-1].data["files_changed"] == []


async def test_failed_edit_not_listed(tmp_path: Path) -> None:
    model = MockModel(
        [
            LLMResponse(tool_calls=[ToolCall(name="search_replace", arguments={"path": "missing.txt", "search": "a", "replace": "b"})]),
            LLMResponse(content="gave up"),
        ]
    )
    h = BaseHarness(model=model, cwd=tmp_path)
    events = [e async for e in h.run_stream("edit")]
    assert events[-1].data["files_changed"] == []


async def test_verifier_feeds_failure_back_then_passes(tmp_path: Path) -> None:
    (tmp_path / "check.py").write_text("import sys; sys.exit(0 if open('ok.txt').read() == 'yes' else 1)")
    model = MockModel(
        [
            _write("ok.txt", "no"),
            LLMResponse(content="finished?"),   # verifier fails -> feedback
            _write("ok.txt", "yes"),
            LLMResponse(content="really finished"),
        ]
    )
    h = VerifiedHarness(model=model, cwd=tmp_path, verify_command=f"{sys.executable} check.py")
    events = [e async for e in h.run_stream("make ok.txt say yes")]
    assert events[-1].type == EventType.DONE
    assert events[-1].data["verification_retries"] == 1
    feedback = [m.content for m in model.calls[2][0] if m.role == Role.USER]
    assert any("Verification failed" in f for f in feedback)
    assert events[-1].data["final_text"] == "really finished"


async def test_verifier_skipped_when_nothing_changed(tmp_path: Path) -> None:
    model = MockModel([LLMResponse(content="just an answer")])
    h = VerifiedHarness(model=model, cwd=tmp_path, verify_command="exit 1")
    events = [e async for e in h.run_stream("question")]
    assert events[-1].data["verification_retries"] == 0
    assert len(model.calls) == 1


async def test_verifier_gives_up_after_retry_limit(tmp_path: Path) -> None:
    model = MockModel([_write("x.txt", "1")] + [LLMResponse(content="done")] * 5)
    h = VerifiedHarness(model=model, cwd=tmp_path, verify_command="exit 3")
    events = [e async for e in h.run_stream("go")]
    assert events[-1].type == EventType.DONE
    assert events[-1].data["verification_retries"] == 2  # MAX_VERIFICATION_RETRIES


def test_detect_test_command(tmp_path: Path) -> None:
    assert detect_test_command(tmp_path) is None
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}')
    assert detect_test_command(tmp_path) == "npm test --silent"
    (tmp_path / "tests").mkdir()
    assert detect_test_command(tmp_path).endswith("-m pytest -q -x")  # type: ignore[union-attr]
