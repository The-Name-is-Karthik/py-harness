"""Progressive-disclosure SKILL.md registry and load_skill tool."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from harness.tools import ToolRegistry


@dataclass(frozen=True, slots=True)
class SkillInfo:
    """Metadata for a discovered SKILL.md file (body is loaded lazily)."""

    name: str
    description: str
    path: Path


class LoadSkillArgs(BaseModel):
    name: str = Field(description="Name of the skill to load from <available_skills>.")


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Extract YAML frontmatter dict and remaining markdown body."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines(keepends=True)
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text
    raw_yaml = "".join(lines[1:end_idx])
    parsed = yaml.safe_load(raw_yaml) or {}
    if not isinstance(parsed, dict):
        parsed = {}
    body = "".join(lines[end_idx + 1 :]).lstrip("\n")
    return {str(k): str(v) for k, v in parsed.items()}, body


class SkillRegistry:
    """Discovers SKILL.md files and exposes progressive disclosure via load_skill."""

    def __init__(
        self,
        cwd: str | Path = ".",
        user_skills_dir: Path | None = None,
    ) -> None:
        self.cwd = Path(cwd).resolve()
        self.user_skills_dir = (
            user_skills_dir
            if user_skills_dir is not None
            else (Path.home() / ".py-harness" / "skills")
        )
        self._skills: dict[str, SkillInfo] = {}
        self.discover()

    def discover(self) -> dict[str, SkillInfo]:
        """Scan project and user skill directories for SKILL.md frontmatter."""
        self._skills.clear()
        roots = [
            self.user_skills_dir,
            self.cwd / ".agents" / "skills",
        ]
        for root in roots:
            if not root.is_dir():
                continue
            for skill_md in sorted(root.glob("*/SKILL.md")):
                if not skill_md.is_file():
                    continue
                text = skill_md.read_text(encoding="utf-8", errors="replace")
                meta, _ = _parse_frontmatter(text)
                name = meta.get("name") or skill_md.parent.name
                description = meta.get("description", "")
                self._skills[name] = SkillInfo(
                    name=name,
                    description=description,
                    path=skill_md,
                )
        return dict(self._skills)

    @property
    def skills(self) -> dict[str, SkillInfo]:
        """Return discovered skill metadata keyed by skill name."""
        return dict(self._skills)

    def format_index(self) -> str:
        """Render <available_skills> index containing only name and description."""
        if not self._skills:
            return ""
        lines = ["<available_skills>"]
        for skill in sorted(self._skills.values(), key=lambda s: s.name):
            lines.append(f"- {skill.name}: {skill.description}")
        lines.append("</available_skills>")
        return "\n".join(lines)

    def load_skill(self, name: str) -> str:
        """Load the full SKILL.md body for the requested skill on demand."""
        info = self._skills.get(name)
        if info is None:
            available = ", ".join(sorted(self._skills)) or "(none)"
            raise ValueError(f"Unknown skill '{name}'. Available: {available}")
        text = info.path.read_text(encoding="utf-8", errors="replace")
        _, body = _parse_frontmatter(text)
        return body

    def register_tool(self, registry: ToolRegistry) -> None:
        """Register the read-only load_skill tool in a ToolRegistry."""
        registry.register(
            "load_skill",
            "Load the full instructions for a skill listed in <available_skills>.",
            LoadSkillArgs,
            self.load_skill,
            is_read_only=True,
        )
