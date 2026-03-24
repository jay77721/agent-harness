"""Example 03: Todo planning — agent manages a TODO list with nag reminders."""

import os
import subprocess
from pathlib import Path

from harness.core.loop import AgentLoop
from harness.core.tools import ToolRegistry
from harness.core.types import ToolSchema
from harness.planning.todo import TodoManager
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

    todos = TodoManager(Path(WORKDIR / ".todos.json"))

    registry = (
        ToolRegistry()
        .bash(run_bash)
        .read_file(run_read)
        .write_file(run_write)
        .register(
            "todo_add", "Add a new TODO item.",
            [
                ToolSchema("content", "string", "Task description"),
                ToolSchema("priority", "string", "Priority: high/medium/low", required=False),
            ],
            lambda content, priority="medium": todos.add(content, priority),
        )
        .register(
            "todo_complete", "Mark a TODO item as completed.",
            [ToolSchema("index", "integer", "Index of the item to complete")],
            lambda index: todos.complete(index),
        )
        .register(
            "todo_list", "List all TODO items.",
            [],
            lambda: todos.list(),
        )
    )

    base_system = (
        f"You are a planning-focused coding agent at {WORKDIR}. "
        "Use tools to solve tasks. Use todo_add/todo_complete/todo_list to manage your plan. "
        "Always create a TODO first, then execute step by step."
    )

    loop = AgentLoop(
        provider=provider,
        system=base_system,
        registry=registry,
    )

    # Inject nag reminder before each LLM call
    def inject_nag(loop_self, **kwargs):
        nag = todos.nag_reminder()
        if nag:
            loop_self.system = base_system + "\n\n" + nag
        else:
            loop_self.system = base_system

    loop.add_hook("pre_loop", inject_nag)

    print("🤖 Agent Harness — Example 03: Todo Planning")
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
