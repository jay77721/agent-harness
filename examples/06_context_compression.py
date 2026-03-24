"""Example 06: Context compression — auto/manual compaction in agent loop."""

import os
import subprocess
from pathlib import Path

from harness.core.loop import AgentLoop
from harness.core.tools import ToolRegistry
from harness.core.types import ToolSchema
from harness.context.compact import ContextCompactor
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

    # Set up compactor with a low threshold for demo
    compactor = ContextCompactor(
        provider=provider,
        threshold=5000,  # Low threshold to trigger in demo
        keep_recent=2,
        transcript_dir=WORKDIR / ".transcripts",
    )

    loop_ref = {"loop": None}  # Mutable ref for closure

    def manual_compact_handler(focus: str = "") -> str:
        """Handler for the compact_context tool."""
        loop = loop_ref["loop"]
        if loop is None:
            return "Error: No active loop"
        before = compactor.estimate_tokens(loop.messages)
        loop.messages = compactor.manual_compact(loop.messages, focus)
        after = compactor.estimate_tokens(loop.messages)
        return f"Context compacted (focus: {focus or 'general'}). Tokens: {before} → {after}"

    registry = (
        ToolRegistry()
        .bash(run_bash)
        .read_file(run_read)
        .write_file(run_write)
        .register(
            "compact_context",
            "Manually compact the conversation context. Optionally specify a focus area.",
            [ToolSchema("focus", "string", "Focus area for the summary (optional)", required=False)],
            manual_compact_handler,
        )
    )

    loop = AgentLoop(
        provider=provider,
        system=(
            f"You are a coding agent at {WORKDIR}. "
            "Use compact_context when the conversation gets long or you lose track."
        ),
        registry=registry,
    )
    loop_ref["loop"] = loop

    # Wrap run with auto-compaction
    original_run = loop.run

    def run_with_compaction(user_input: str, **kwargs) -> str:
        result = original_run(user_input, **kwargs)
        if compactor.should_compact(loop.messages):
            print("  ⏳ Auto-compacting context...")
            loop.messages = compactor.auto_compact(loop.messages)
            print(f"  ✅ Context compacted (est. {compactor.estimate_tokens(loop.messages)} tokens)")
        return result

    loop.run = run_with_compaction

    print("🤖 Agent Harness — Example 06: Context Compression")
    print("   Tools:", registry.names())
    print("   Threshold:", compactor.threshold, "tokens")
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
