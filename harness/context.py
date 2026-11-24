"""Hierarchical AGENTS.md context discovery."""

from __future__ import annotations

from pathlib import Path


def _find_git_root(start: Path) -> Path | None:
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def discover_context(cwd: Path | str) -> str:
    """Walk from git root (or parent chain) down to cwd, collecting AGENTS.md blocks."""
    current = Path(cwd).resolve()
    git_root = _find_git_root(current)

    chain: list[Path] = []
    for candidate in (current, *current.parents):
        chain.append(candidate)
        if git_root is not None and candidate == git_root:
            break

    blocks: list[str] = []
    for directory in reversed(chain):
        agents_file = directory / "AGENTS.md"
        if agents_file.is_file():
            content = agents_file.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                blocks.append(f'<ctx path="{agents_file}">\n{content}\n</ctx>')

    return "\n\n".join(blocks)
