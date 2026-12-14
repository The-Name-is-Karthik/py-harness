"""Optional verification hook: run the project's tests before the agent may finish."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from harness.base import BaseHarness
from harness.tools import _safe_env
from harness.types import HarnessState, Message

MAX_FEEDBACK_CHARS = 3000


def detect_test_command(cwd: str | Path) -> str | None:
    """Best-effort guess of a project's test command from common marker files."""
    root = Path(cwd)
    if (root / "pyproject.toml").is_file() or (root / "pytest.ini").is_file() or (root / "tests").is_dir():
        python = "python" if shutil.which("python") else "python3"
        return f"{python} -m pytest -q -x"
    package_json = root / "package.json"
    if package_json.is_file() and '"test"' in package_json.read_text(encoding="utf-8", errors="replace"):
        return "npm test --silent"
    return None


class VerifiedHarness(BaseHarness):
    """BaseHarness that runs `verify_command` before finishing after files were changed.

    If the command fails, its output is fed back to the model (up to the base class's
    MAX_VERIFICATION_RETRIES). The hook is synchronous by contract, so the command blocks
    the event loop while it runs; keep `verify_timeout` modest.
    """

    def __init__(
        self,
        *args: object,
        verify_command: str | None = None,
        verify_timeout: float = 300.0,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.verify_command = verify_command
        self.verify_timeout = verify_timeout

    def verify_before_finish(self, messages: list[Message], state: HarnessState) -> str | None:
        changed = state.metadata.get("files_changed", [])
        if self.verify_command and changed:
            feedback = self._run_verification(len(changed))
            if feedback:
                return feedback
        return super().verify_before_finish(messages, state)

    def _run_verification(self, change_count: int) -> str | None:
        if self.state.metadata.get("verified_change_count") == change_count:
            return None  # this exact change set already passed
        assert self.verify_command is not None
        try:
            proc = subprocess.run(
                self.verify_command,
                shell=True,
                check=False,
                cwd=self.cwd,
                capture_output=True,
                text=True,
                timeout=self.verify_timeout,
                env=_safe_env(),
            )
        except subprocess.TimeoutExpired:
            return (
                f"Verification command `{self.verify_command}` timed out after "
                f"{self.verify_timeout:.0f}s. Make it pass before finishing."
            )
        if proc.returncode == 0:
            self.state.metadata["verified_change_count"] = change_count
            return None
        output = (proc.stdout + proc.stderr).strip()[-MAX_FEEDBACK_CHARS:]
        return (
            f"Verification failed: `{self.verify_command}` exited with {proc.returncode}. "
            f"Fix the problems and make it pass before finishing.\n{output}"
        )
