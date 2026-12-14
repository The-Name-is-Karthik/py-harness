"""In-memory file checkpoints so a run's `write_file` / `search_replace` edits can be undone."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from harness.types import ToolCall

EDIT_TOOLS = frozenset({"write_file", "search_replace"})
MAX_FILE_BYTES = 5_000_000
MAX_RUNS = 20


@dataclass
class _Snapshot:
    path: Path
    previous: bytes | None  # None => the file did not exist before the edit


@dataclass
class CheckpointStore:
    """Records each file's pre-edit contents once per run; `undo_last_run` restores them.

    Only edits made through `write_file` / `search_replace` are tracked; `bash` edits are not.
    """

    cwd: Path
    _runs: list[list[_Snapshot]] = field(default_factory=list)

    def begin_run(self) -> None:
        self._runs.append([])
        del self._runs[:-MAX_RUNS]

    def snapshot(self, call: ToolCall) -> None:
        """Capture the target's current contents before an edit tool runs."""
        if call.name not in EDIT_TOOLS or not self._runs:
            return
        raw = str(call.arguments.get("path") or call.arguments.get("file_path") or "")
        if not raw:
            return
        path = Path(raw)
        path = (path if path.is_absolute() else self.cwd / path).resolve()
        current = self._runs[-1]
        if any(s.path == path for s in current):
            return  # keep the oldest state within a run
        try:
            if path.is_file():
                if path.stat().st_size > MAX_FILE_BYTES:
                    return
                current.append(_Snapshot(path, path.read_bytes()))
            elif not path.exists():
                current.append(_Snapshot(path, None))
        except OSError:
            return

    def undo_last_run(self) -> list[str]:
        """Restore every file edited in the most recent run that has edits; return their paths."""
        while self._runs and not self._runs[-1]:
            self._runs.pop()
        if not self._runs:
            return []
        restored: list[str] = []
        for snap in reversed(self._runs.pop()):
            if snap.previous is None:
                snap.path.unlink(missing_ok=True)
            else:
                snap.path.parent.mkdir(parents=True, exist_ok=True)
                snap.path.write_bytes(snap.previous)
            try:
                restored.append(snap.path.relative_to(self.cwd).as_posix())
            except ValueError:
                restored.append(str(snap.path))
        return restored[::-1]
