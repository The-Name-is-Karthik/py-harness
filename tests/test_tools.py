"""Unit tests for harness.tools (ToolRegistry and core tools)."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.tools import MAX_OUTPUT_CHARS, create_default_registry


def test_registry_metadata_and_schemas(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    names = {s["name"] for s in reg.schemas()}
    assert names == {
        "bash",
        "read_file",
        "write_file",
        "search_replace",
        "glob_files",
        "grep_files",
    }
    assert reg.is_read_only("read_file") is True
    assert reg.is_read_only("glob_files") is True
    assert reg.is_read_only("grep_files") is True
    assert reg.is_read_only("bash") is False
    assert reg.is_read_only("write_file") is False
    assert reg.is_read_only("search_replace") is False


async def test_registry_validation_and_unknown_tool(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    with pytest.raises(ValueError, match="Unknown tool"):
        await reg.execute("nonexistent", {})
    with pytest.raises(ValueError, match="Invalid arguments for 'read_file'.*offset"):
        await reg.execute("read_file", {"path": "a.txt", "offset": -1})


async def test_write_and_read_file(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    out = await reg.execute(
        "write_file",
        {"path": "nested/dir/hello.txt", "content": "alpha\nbeta\ngamma\ndelta\n"},
    )
    assert "Wrote" in out
    assert (tmp_path / "nested/dir/hello.txt").read_text(encoding="utf-8").startswith("alpha")

    read_out = await reg.execute(
        "read_file",
        {"path": "nested/dir/hello.txt", "offset": 1, "limit": 2},
    )
    assert read_out == "2: beta\n3: gamma"

    with pytest.raises(FileNotFoundError):
        await reg.execute("read_file", {"path": "missing.txt"})


async def test_search_replace_unique_and_errors(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    target = tmp_path / "sample.py"
    target.write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")

    # 0 matches -> clear error
    with pytest.raises(ValueError, match="not found"):
        await reg.execute(
            "search_replace",
            {"path": "sample.py", "search": "z = 3", "replace": "z = 4"},
        )

    # >1 matches -> clear error
    with pytest.raises(ValueError, match="matched 2 times"):
        await reg.execute(
            "search_replace",
            {"path": "sample.py", "search": "x = 1", "replace": "x = 9"},
        )

    # Empty search -> clear error
    with pytest.raises(ValueError, match="must not be empty"):
        await reg.execute(
            "search_replace",
            {"path": "sample.py", "search": "", "replace": "x"},
        )

    # Unique match -> succeeds
    res = await reg.execute(
        "search_replace",
        {"path": "sample.py", "search": "y = 2", "replace": "y = 42"},
    )
    assert "Replaced 1 occurrence" in res
    assert target.read_text(encoding="utf-8") == "x = 1\ny = 42\nx = 1\n"


async def test_glob_and_grep_files(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    (tmp_path / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub/b.py").write_text("def bar():\n    return foo()\n", encoding="utf-8")

    glob_out = await reg.execute("glob_files", {"pattern": "**/*.py"})
    assert glob_out.splitlines() == ["a.py", "sub/b.py"]

    empty_glob = await reg.execute("glob_files", {"pattern": "*.rs"})
    assert empty_glob == "(no matches)"

    grep_out = await reg.execute("grep_files", {"pattern": "foo"})
    assert "a.py:1:def foo():" in grep_out
    assert "sub/b.py:2:    return foo()" in grep_out

    empty_grep = await reg.execute("grep_files", {"pattern": "zzz_no_hit"})
    assert empty_grep == "(no matches)"


async def test_bash_execution_truncation_and_timeout(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)

    ok = await reg.execute("bash", {"cmd": "echo hello_harness"})
    assert ok.strip() == "hello_harness"

    fail = await reg.execute("bash", {"cmd": "echo err >&2; exit 3"})
    assert "Exit code: 3" in fail
    assert "err" in fail

    big = await reg.execute(
        "bash",
        {"cmd": f"python3 -c 'print(\"A\" * {MAX_OUTPUT_CHARS + 500})'"},
    )
    assert len(big) <= MAX_OUTPUT_CHARS + 100
    assert "truncated" in big

    with pytest.raises(TimeoutError, match="timed out"):
        await reg.execute("bash", {"cmd": "sleep 10", "timeout": 1})
