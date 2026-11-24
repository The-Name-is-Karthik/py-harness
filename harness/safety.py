"""Policy-as-code safety modes, workspace boundary checks, and hardcoded deny floor."""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any


class ApprovalMode(StrEnum):
    """Execution approval mode for tool calls."""

    PLAN = "plan"
    DEFAULT = "default"
    YOLO = "yolo"


# Immutable tuple frozen at module import; enforced in ALL modes including YOLO.
HARDCODED_DENY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+(-[a-zA-Z]*[rR][a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*[rR]|--recursive\s+--force|--force\s+--recursive)\s+(/(\*|\s|$)|--no-preserve-root\s+/)"),
    re.compile(r"\brm\s+(-[a-zA-Z]*[rR][a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*[rR])\s+(~(/|\s|$)|\$HOME\b|\$\{HOME\})"),
    re.compile(r"\bmkfs(\.\w+)?\b"),
    re.compile(r"\bdd\b.*\bof=/dev/"),
    re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;?\s*:"),
    re.compile(r"\b(curl|wget|nc|ncat|scp|rsync)\b.*(\.env\b|id_rsa|\.ssh/|credentials)"),
    re.compile(r"\b(cat|head|tail|printenv|env)\b.*(\.env\b|id_rsa|\.ssh/).*\|\s*(curl|wget|nc|ncat)\b"),
)

ApprovalCallback = Callable[[str, dict[str, Any], str], Awaitable[bool] | bool]


@dataclass(slots=True)
class SafetyCheckResult:
    """Outcome of a safety policy evaluation."""

    allowed: bool
    reason: str | None = None
    approval_requested: bool = False


def matches_deny_floor(cmd: str) -> str | None:
    """Return matching pattern description if cmd hits the hardcoded deny floor."""
    for pattern in HARDCODED_DENY_PATTERNS:
        if pattern.search(cmd):
            return f"Blocked by hardcoded safety deny floor (pattern: {pattern.pattern})"
    return None


class SafetyPolicy:
    """Enforces ApprovalMode, hardcoded deny floor, and workspace boundaries."""

    def __init__(
        self,
        mode: ApprovalMode = ApprovalMode.DEFAULT,
        cwd: str | Path = ".",
        approval_callback: ApprovalCallback | None = None,
    ) -> None:
        self.mode = mode
        self.cwd = Path(cwd).resolve()
        self.approval_callback = approval_callback

    async def _request_approval(
        self,
        tool_name: str,
        args: dict[str, Any],
        reason: str,
    ) -> bool:
        if self.approval_callback is None:
            return False
        res = self.approval_callback(tool_name, args, reason)
        if inspect.isawaitable(res):
            return bool(await res)
        return bool(res)

    def _is_outside_workspace(self, tool_name: str, args: dict[str, Any]) -> Path | None:
        if tool_name not in {"write_file", "search_replace"}:
            return None
        raw_path = args.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            return None
        candidate = Path(raw_path)
        resolved = candidate.resolve() if candidate.is_absolute() else (self.cwd / candidate).resolve()
        if not resolved.is_relative_to(self.cwd):
            return resolved
        return None

    async def check_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        is_read_only: bool,
    ) -> SafetyCheckResult:
        """Evaluate whether a tool call is permitted under the active policy."""
        # 1. Hardcoded deny floor applies in ALL modes (including YOLO).
        if tool_name == "bash":
            cmd = str(args.get("cmd", ""))
            deny_reason = matches_deny_floor(cmd)
            if deny_reason is not None:
                return SafetyCheckResult(allowed=False, reason=deny_reason)

        # 2. PLAN mode: strictly read-only tools only.
        if self.mode == ApprovalMode.PLAN and not is_read_only:
            return SafetyCheckResult(
                allowed=False,
                reason=f"PLAN mode denies mutating/execution tool '{tool_name}'.",
            )

        # 3. Workspace boundary check for file-mutating tools.
        outside_path = self._is_outside_workspace(tool_name, args)
        if outside_path is not None:
            reason = f"Write outside workspace ({outside_path} not in {self.cwd})"
            approved = await self._request_approval(tool_name, args, reason)
            if not approved:
                return SafetyCheckResult(
                    allowed=False,
                    reason=f"Denied: {reason}.",
                    approval_requested=True,
                )
            return SafetyCheckResult(allowed=True, approval_requested=True)

        # 4. YOLO mode: all remaining tools auto-approved.
        if self.mode == ApprovalMode.YOLO:
            return SafetyCheckResult(allowed=True)

        # 5. DEFAULT mode: read-only auto-approved; mutating tools require approval callback.
        if is_read_only:
            return SafetyCheckResult(allowed=True)

        reason = f"Approval required for '{tool_name}'"
        approved = await self._request_approval(tool_name, args, reason)
        if not approved:
            return SafetyCheckResult(
                allowed=False,
                reason=f"Tool '{tool_name}' was not approved.",
                approval_requested=True,
            )
        return SafetyCheckResult(allowed=True, approval_requested=True)
