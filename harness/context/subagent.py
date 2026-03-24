"""Subagent dispatcher: run child agents with isolated context."""

from __future__ import annotations

import logging

from harness.core.tools import ToolRegistry
from harness.providers.base import LLMProvider

logger = logging.getLogger(__name__)


class SubagentDispatcher:
    """Dispatch a subagent with an independent messages list.

    The subagent shares the file system (via the parent's ToolRegistry) but has
    its own conversation context. It returns only the final text response;
    intermediate context is discarded.

    Usage:
        dispatcher = SubagentDispatcher(provider, registry)
        summary = dispatcher.dispatch(
            prompt="Search for all TODO comments and list them.",
            description="TODO finder",
        )
    """

    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry,
        max_rounds: int = 30,
        exclude_tools: list[str] | None = None,
    ):
        self.provider = provider
        self.registry = registry
        self.max_rounds = max_rounds
        self.exclude_tools = set(exclude_tools or [])

    def dispatch(
        self,
        prompt: str,
        description: str = "",
        system: str = "",
    ) -> str:
        """Run a subagent task and return only the final text response.

        Args:
            prompt: The task prompt for the child agent.
            description: Human-readable description of the subtask.
            system: Custom system prompt for the child (uses default if empty).

        Returns:
            The final text response from the subagent.
        """
        desc_prefix = f"[Subagent: {description}]\n\n" if description else ""
        messages = [{"role": "user", "content": desc_prefix + prompt}]

        child_system = system or self._default_child_system()
        child_tools = self._build_child_tools()

        logger.info(f"Dispatching subagent: {description or prompt[:60]}")

        for round_num in range(self.max_rounds):
            response = self.provider.chat(
                system=child_system,
                messages=messages,
                tools=child_tools,
                max_tokens=8000,
            )

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                logger.info(f"Subagent finished in {round_num + 1} round(s)")
                return response.text()

            # Execute tools
            results = []
            for tool_call in response.tool_uses():
                name = tool_call["name"]
                tool_input = tool_call["input"]
                tool_id = tool_call["id"]

                output = self.registry.dispatch(name, **tool_input)
                results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": str(output)[:50000],
                })

            messages.append({"role": "user", "content": results})

        logger.warning("Subagent hit max rounds")
        return "Error: Subagent hit max rounds without completing"

    def _build_child_tools(self) -> list[dict] | None:
        """Build the tool list for the child, excluding dangerous tools."""
        if not self.registry.names():
            return None

        filtered = []
        for name in self.registry.names():
            if name in self.exclude_tools:
                continue
            tool = self.registry.get(name)
            if tool:
                filtered.append(tool.to_anthropic())

        return filtered if filtered else None

    def _default_child_system(self) -> str:
        """Default system prompt for child agents."""
        return (
            "You are a focused subagent. Complete the given task efficiently. "
            "Use available tools to read and write files, run commands, etc. "
            "Return a clear, concise summary of what you found or did. "
            "Do not ask for clarification — do your best with the given task."
        )
