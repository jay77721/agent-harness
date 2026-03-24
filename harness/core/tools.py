"""Tool registry: register, discover, dispatch tools."""

from __future__ import annotations

from typing import Callable

from harness.core.types import ToolDef, ToolSchema


class ToolRegistry:
    """Central registry for agent tools.

    Usage:
        registry = ToolRegistry()
        registry.bash(lambda command: run_bash(command))
        registry.read_file(lambda path: run_read(path))
        registry.to_anthropic()  # -> list[dict] for API call
    """

    def __init__(self):
        self._tools: dict[str, ToolDef] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: list[ToolSchema],
        handler: Callable[..., str],
    ) -> "ToolRegistry":
        """Register a tool with full specification."""
        self._tools[name] = ToolDef(name, description, parameters, handler)
        return self

    # -- Convenience methods for common tools --

    def bash(self, handler: Callable[[str], str], dangerous: list[str] | None = None) -> "ToolRegistry":
        """Register a bash/shell tool with safety filtering."""
        safe_handler = self._wrap_safe(handler, dangerous or [
            "rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"
        ])
        return self.register(
            "bash", "Run a shell command.",
            [ToolSchema("command", "string", "The shell command to execute")],
            safe_handler,
        )

    def read_file(self, handler: Callable[[str, int | None], str]) -> "ToolRegistry":
        return self.register(
            "read_file", "Read file contents.",
            [
                ToolSchema("path", "string", "File path to read"),
                ToolSchema("limit", "integer", "Max lines to read", required=False),
            ],
            handler,
        )

    def write_file(self, handler: Callable[[str, str], str]) -> "ToolRegistry":
        return self.register(
            "write_file", "Write content to a file (creates parent dirs).",
            [
                ToolSchema("path", "string", "File path to write"),
                ToolSchema("content", "string", "Content to write"),
            ],
            handler,
        )

    def edit_file(self, handler: Callable[[str, str, str], str]) -> "ToolRegistry":
        return self.register(
            "edit_file", "Replace exact text in a file.",
            [
                ToolSchema("path", "string", "File path to edit"),
                ToolSchema("old_text", "string", "Exact text to find"),
                ToolSchema("new_text", "string", "Replacement text"),
            ],
            handler,
        )

    # -- Format conversion --

    def to_anthropic(self) -> list[dict]:
        """Convert all tools to Anthropic API format."""
        return [t.to_anthropic() for t in self._tools.values()]

    def to_openai(self) -> list[dict]:
        """Convert all tools to OpenAI function calling format."""
        return [t.to_openai() for t in self._tools.values()]

    def dispatch(self, name: str, **kwargs) -> str:
        """Execute a tool by name."""
        tool = self._tools.get(name)
        if not tool:
            return f"Error: Unknown tool '{name}'. Available: {list(self._tools.keys())}"
        try:
            return str(tool.handler(**kwargs))
        except Exception as e:
            return f"Error executing {name}: {e}"

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def get(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    # -- Helpers --

    @staticmethod
    def _wrap_safe(handler: Callable, dangerous_patterns: list[str]) -> Callable:
        """Wrap a handler with dangerous-command filtering."""
        def safe_handler(command: str, **kwargs) -> str:
            if any(d in command for d in dangerous_patterns):
                return "Error: Dangerous command blocked"
            return handler(command, **kwargs)
        return safe_handler
