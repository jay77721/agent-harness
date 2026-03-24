"""Shared type definitions for agent-harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolSchema:
    """JSON Schema for a tool parameter."""
    name: str
    type: str = "string"
    description: str = ""
    required: bool = True
    enum: list[str] | None = None


@dataclass
class ToolDef:
    """Definition of a tool that an agent can call."""
    name: str
    description: str
    parameters: list[ToolSchema]
    handler: Callable[..., str]

    def to_anthropic(self) -> dict:
        """Convert to Anthropic API tool format."""
        properties = {}
        required = []
        for p in self.parameters:
            prop: dict[str, Any] = {"type": p.type, "description": p.description}
            if p.enum:
                prop["enum"] = p.enum
            properties[p.name] = prop
            if p.required:
                required.append(p.name)
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }

    def to_openai(self) -> dict:
        """Convert to OpenAI function calling format."""
        properties = {}
        required = []
        for p in self.parameters:
            prop: dict[str, Any] = {"type": p.type, "description": p.description}
            if p.enum:
                prop["enum"] = p.enum
            properties[p.name] = prop
            if p.required:
                required.append(p.name)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }


@dataclass
class ToolResult:
    """Result from executing a tool call."""
    tool_use_id: str
    content: str
    is_error: bool = False

    def to_anthropic(self) -> dict:
        d: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": self.tool_use_id,
            "content": self.content,
        }
        if self.is_error:
            d["is_error"] = True
        return d

    def to_openai(self) -> dict:
        return {
            "role": "tool",
            "tool_call_id": self.tool_use_id,
            "content": self.content,
        }


@dataclass
class AgentResponse:
    """Normalized response from an LLM provider."""
    content: list[Any]  # text blocks + tool_use blocks
    stop_reason: str  # "end_turn" | "tool_use"
    usage: dict | None = None

    def text(self) -> str:
        """Extract all text content."""
        parts = []
        for block in self.content:
            if hasattr(block, "text"):
                parts.append(block.text)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block["text"])
        return "\n".join(parts)

    def tool_uses(self) -> list[dict]:
        """Extract all tool_use blocks."""
        tools = []
        for block in self.content:
            if hasattr(block, "type") and block.type == "tool_use":
                tools.append({"id": block.id, "name": block.name, "input": block.input})
            elif isinstance(block, dict) and block.get("type") == "tool_use":
                tools.append(block)
        return tools
