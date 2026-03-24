"""Base LLM provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from harness.core.types import AgentResponse


class LLMProvider(ABC):
    """Abstract base for LLM providers."""

    @abstractmethod
    def chat(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 8000,
    ) -> AgentResponse:
        """Send a chat completion request."""
        ...
