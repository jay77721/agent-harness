"""Agent loop: the core while-loop that drives agent execution."""

from __future__ import annotations

import logging
from typing import Callable

from harness.core.types import AgentResponse, ToolResult
from harness.core.tools import ToolRegistry
from harness.providers.base import LLMProvider

logger = logging.getLogger(__name__)


class AgentLoop:
    """The minimal agent loop.

    Pattern:
        while stop_reason == "tool_use":
            response = LLM(messages, tools)
            execute tools
            append results

    Usage:
        provider = AnthropicProvider(api_key="sk-...")
        registry = ToolRegistry().bash(handler).read_file(handler)
        loop = AgentLoop(provider=provider, system="You are a coding agent.", registry=registry)
        result = loop.run("List all Python files")
    """

    def __init__(
        self,
        provider: LLMProvider,
        system: str,
        registry: ToolRegistry,
        max_tokens: int = 8000,
        max_rounds: int = 50,
        hooks: dict[str, list[Callable]] | None = None,
    ):
        self.provider = provider
        self.system = system
        self.registry = registry
        self.max_tokens = max_tokens
        self.max_rounds = max_rounds
        self.messages: list[dict] = []
        self.hooks = hooks or {}  # "pre_tool", "post_tool", "pre_loop", "post_loop"

    def run(self, user_input: str, *, fresh: bool = False) -> str:
        """Run one user interaction through the agent loop.

        Args:
            user_input: The user's message.
            fresh: If True, clear message history first.

        Returns:
            The final text response from the agent.
        """
        if fresh:
            self.messages = []

        self.messages.append({"role": "user", "content": user_input})

        for _ in range(self.max_rounds):
            self._fire_hook("pre_loop")

            response = self.provider.chat(
                system=self.system,
                messages=self.messages,
                tools=self.registry.to_anthropic(),
                max_tokens=self.max_tokens,
            )

            # Append assistant turn
            self.messages.append({"role": "assistant", "content": response.content})

            # Model didn't call tools -> we're done
            if response.stop_reason != "tool_use":
                self._fire_hook("post_loop")
                return response.text()

            # Execute tools and collect results
            results = self._execute_tools(response)
            self.messages.append({"role": "user", "content": [r.to_anthropic() for r in results]})

            self._fire_hook("post_loop")

        return "Error: Max rounds exceeded"

    def run_messages(self, messages: list[dict]) -> str:
        """Run with a pre-built messages list (for subagents or replay)."""
        self.messages = messages[:]
        for _ in range(self.max_rounds):
            response = self.provider.chat(
                system=self.system,
                messages=self.messages,
                tools=self.registry.to_anthropic(),
                max_tokens=self.max_tokens,
            )
            self.messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                return response.text()
            results = self._execute_tools(response)
            self.messages.append({"role": "user", "content": [r.to_anthropic() for r in results]})
        return "Error: Max rounds exceeded"

    def _execute_tools(self, response: AgentResponse) -> list[ToolResult]:
        """Execute all tool_use blocks in the response."""
        results = []
        for tool_call in response.tool_uses():
            name = tool_call["name"]
            tool_input = tool_call["input"]
            tool_id = tool_call["id"]

            # Pre-tool hook
            self._fire_hook("pre_tool", name=name, input=tool_input)

            logger.info(f"Tool: {name}({tool_input})")
            output = self.registry.dispatch(name, **tool_input)

            result = ToolResult(tool_use_id=tool_id, content=str(output)[:50000])
            results.append(result)

            # Post-tool hook
            self._fire_hook("post_tool", name=name, input=tool_input, output=output)

        return results

    def _fire_hook(self, hook_name: str, **kwargs):
        """Fire all registered hooks for a given event."""
        for hook in self.hooks.get(hook_name, []):
            try:
                hook(self, **kwargs)
            except Exception as e:
                logger.warning(f"Hook {hook_name} failed: {e}")

    def add_hook(self, hook_name: str, callback: Callable):
        """Register a hook callback."""
        self.hooks.setdefault(hook_name, []).append(callback)

    @property
    def message_count(self) -> int:
        return len(self.messages)

    def clear(self):
        """Clear message history."""
        self.messages = []
