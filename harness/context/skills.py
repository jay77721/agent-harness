"""Skill loader: load skill markdown files on-demand via tool calls."""

from __future__ import annotations

from pathlib import Path

from harness.core.types import ToolDef, ToolSchema


class SkillLoader:
    """Load skill markdown files on-demand via tool_result injection.

    Skills are stored as SKILL.md files in subdirectories of the skills directory.
    Rather than loading all skills into the system prompt (which wastes tokens),
    skills are injected via tool_result when the agent explicitly requests them.

    Usage:
        loader = SkillLoader(Path(".skills"))
        registry.register_tool(loader.list_tool())
        registry.register_tool(loader.load_tool())
    """

    def __init__(self, skills_dir: Path = Path(".skills")):
        self.skills_dir = skills_dir

    def discover(self) -> list[str]:
        """Scan the skills directory and return available skill names.

        Returns:
            List of skill directory names that contain a SKILL.md file.
        """
        if not self.skills_dir.exists():
            return []
        skills = []
        for child in sorted(self.skills_dir.iterdir()):
            if child.is_dir() and (child / "SKILL.md").exists():
                skills.append(child.name)
        return skills

    def load(self, name: str) -> str:
        """Load a skill's SKILL.md content.

        Args:
            name: The skill name (directory name).

        Returns:
            The SKILL.md content, or an error message.
        """
        skill_path = self.skills_dir / name / "SKILL.md"
        if not skill_path.exists():
            available = self.discover()
            return f"Error: Skill '{name}' not found. Available: {available}"
        return skill_path.read_text(encoding="utf-8")

    def list_tool(self) -> ToolDef:
        """Return a ToolDef for the 'list_skills' tool."""
        return ToolDef(
            name="list_skills",
            description="List all available skills that can be loaded.",
            parameters=[],
            handler=lambda: self._list_handler(),
        )

    def load_tool(self) -> ToolDef:
        """Return a ToolDef for the 'load_skill' tool."""
        return ToolDef(
            name="load_skill",
            description="Load a skill by name. Returns the SKILL.md content as guidance.",
            parameters=[
                ToolSchema("name", "string", "The skill name to load (from list_skills)"),
            ],
            handler=lambda name: self.load(name),
        )

    def _list_handler(self) -> str:
        """Handler for the list_skills tool."""
        skills = self.discover()
        if not skills:
            return "No skills available. Place SKILL.md files in subdirectories of the skills directory."
        return "Available skills:\n" + "\n".join(f"  - {s}" for s in skills)
