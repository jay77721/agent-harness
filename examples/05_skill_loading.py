"""Example 05: Skill loading — agent loads skills on-demand via tool calls."""

import os
import subprocess
from pathlib import Path

from harness.core.loop import AgentLoop
from harness.core.tools import ToolRegistry
from harness.context.skills import SkillLoader
from harness.providers.anthropic_provider import AnthropicProvider

WORKDIR = Path.cwd()


def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not str(path).startswith(str(WORKDIR)):
        raise ValueError(f"Path escapes workspace: {p}")
    return path


def run_bash(command: str) -> str:
    try:
        r = subprocess.run(
            command, shell=True, cwd=WORKDIR,
            capture_output=True, text=True, timeout=120,
        )
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"


def run_read(path: str, limit: int = None) -> str:
    try:
        lines = safe_path(path).read_text().splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    try:
        fp = safe_path(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"


def main():
    provider = AnthropicProvider(
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        model=os.getenv("MODEL_ID", "claude-sonnet-4-20250514"),
        base_url=os.getenv("ANTHROPIC_BASE_URL") or None,
    )

    # Set up SkillLoader
    skills_dir = WORKDIR / ".skills"
    loader = SkillLoader(skills_dir)

    # Create a demo skill if .skills doesn't exist
    if not skills_dir.exists():
        demo_skill_dir = skills_dir / "code-review"
        demo_skill_dir.mkdir(parents=True, exist_ok=True)
        (demo_skill_dir / "SKILL.md").write_text(
            "# Code Review Skill\n\n"
            "When reviewing code, check for:\n"
            "1. Correctness and logic errors\n"
            "2. Performance issues\n"
            "3. Security vulnerabilities\n"
            "4. Code style and readability\n"
            "5. Test coverage\n\n"
            "Provide actionable feedback with line references."
        )
        print(f"📁 Created demo skill at {demo_skill_dir}\n")

    # Build registry with standard tools + skill tools
    registry = (
        ToolRegistry()
        .bash(run_bash)
        .read_file(run_read)
        .write_file(run_write)
    )

    # Register skill tools from loader
    list_def = loader.list_tool()
    load_def = loader.load_tool()
    registry.register(list_def.name, list_def.description, list_def.parameters, list_def.handler)
    registry.register(load_def.name, load_def.description, load_def.parameters, load_def.handler)

    loop = AgentLoop(
        provider=provider,
        system=(
            f"You are a coding agent at {WORKDIR}. "
            "You have list_skills and load_skill tools. "
            "If a task matches a skill domain, load it first for guidance."
        ),
        registry=registry,
    )

    print("🤖 Agent Harness — Example 05: Skill Loading")
    print("   Tools:", registry.names())
    print("   Type 'q' to quit.\n")

    while True:
        try:
            query = input("\033[36magent >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit"):
            break
        result = loop.run(query)
        print(result)
        print()


if __name__ == "__main__":
    main()
