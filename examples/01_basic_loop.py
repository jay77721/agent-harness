"""Example 01: Basic agent loop with bash tool."""

import os
import subprocess
from pathlib import Path

from harness.core.loop import AgentLoop
from harness.core.tools import ToolRegistry
from harness.providers.anthropic_provider import AnthropicProvider

WORKDIR = Path.cwd()


def run_bash(command: str) -> str:
    """Execute a shell command safely."""
    try:
        r = subprocess.run(
            command, shell=True, cwd=WORKDIR,
            capture_output=True, text=True, timeout=120,
        )
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"


def main():
    # Build provider
    provider = AnthropicProvider(
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        model=os.getenv("MODEL_ID", "claude-sonnet-4-20250514"),
        base_url=os.getenv("ANTHROPIC_BASE_URL") or None,
    )

    # Build tool registry — just bash
    registry = ToolRegistry().bash(run_bash)

    # Build agent loop
    loop = AgentLoop(
        provider=provider,
        system=f"You are a coding agent at {WORKDIR}. Use bash to solve tasks. Act, don't explain.",
        registry=registry,
    )

    print("🤖 Agent Harness — Example 01: Basic Loop")
    print("   Tools:", registry.names())
    print("   Type 'q' to quit.\n")

    while True:
        try:
            query = input("\033[36magent >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        result = loop.run(query)
        print(result)
        print()


if __name__ == "__main__":
    main()
