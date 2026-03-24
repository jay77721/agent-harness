"""Example 04: Subagent dispatch — parent agent delegates to child agents."""

import os
import subprocess
from pathlib import Path

from harness.core.loop import AgentLoop
from harness.core.tools import ToolRegistry
from harness.core.types import ToolSchema
from harness.context.subagent import SubagentDispatcher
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

    registry = (
        ToolRegistry()
        .bash(run_bash)
        .read_file(run_read)
        .write_file(run_write)
    )

    # Create dispatcher — excludes "task" to prevent recursion
    dispatcher = SubagentDispatcher(
        provider=provider,
        registry=registry,
        max_rounds=20,
        exclude_tools=["task"],
    )

    # Register the "task" tool for delegation
    registry.register(
        "task",
        "Delegate a task to a subagent. Returns a summary of results.",
        [
            ToolSchema("prompt", "string", "The task description for the subagent"),
            ToolSchema("description", "string", "Short label for the subtask", required=False),
        ],
        lambda prompt, description="": dispatcher.dispatch(prompt, description),
    )

    loop = AgentLoop(
        provider=provider,
        system=(
            f"You are a planning agent at {WORKDIR}. "
            "For complex tasks, use the 'task' tool to delegate subtasks. "
            "Coordinate multiple subagents and combine their results."
        ),
        registry=registry,
    )

    print("🤖 Agent Harness — Example 04: Subagent Dispatch")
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
