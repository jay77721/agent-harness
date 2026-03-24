"""Context compactor: three-layer compression strategy for agent conversations."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from harness.providers.base import LLMProvider

logger = logging.getLogger(__name__)


class ContextCompactor:
    """Three-layer context compression for long agent conversations.

    Layers:
        1. micro_compact — silent per-round compression of old tool results.
        2. auto_compact — LLM-summarize when token estimate exceeds threshold.
        3. manual_compact — agent-triggered summarization with optional focus.

    Usage:
        compactor = ContextCompactor(provider, threshold=50000)
        if compactor.should_compact(messages):
            messages = compactor.auto_compact(messages)
    """

    def __init__(
        self,
        provider: LLMProvider,
        threshold: int = 50000,
        keep_recent: int = 3,
        transcript_dir: Path = Path(".transcripts"),
    ):
        self.provider = provider
        self.threshold = threshold
        self.keep_recent = keep_recent
        self.transcript_dir = transcript_dir

    def micro_compact(self, messages: list[dict]) -> list[dict]:
        """Layer 1: Silent per-round compression.

        Replaces old tool_result content with brief summaries, keeping only
        the last `keep_recent` tool results intact.

        Args:
            messages: The conversation messages list.

        Returns:
            A new messages list with old tool results compressed.
        """
        # Find all messages that contain tool results (user role with list content)
        tool_result_indices = []
        for i, msg in enumerate(messages):
            if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                for block in msg["content"]:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        tool_result_indices.append(i)
                        break

        if len(tool_result_indices) <= self.keep_recent:
            return messages

        # Indices to compress (all except the last keep_recent)
        to_compress = set(tool_result_indices[: -self.keep_recent])

        new_messages = []
        for i, msg in enumerate(messages):
            if i in to_compress and isinstance(msg.get("content"), list):
                compressed_content = []
                for block in msg["content"]:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        tool_id = block.get("tool_use_id", "?")
                        compressed_content.append({
                            "type": "tool_result",
                            "tool_use_id": tool_id,
                            "content": f"[Previous tool result compressed — {len(str(block.get('content', '')))} chars]",
                        })
                    else:
                        compressed_content.append(block)
                new_messages.append({**msg, "content": compressed_content})
            else:
                new_messages.append(msg)

        return new_messages

    def auto_compact(self, messages: list[dict]) -> list[dict]:
        """Layer 2: Auto-compact when tokens exceed threshold.

        Saves the full transcript, then asks the LLM to summarize the
        conversation so far. Returns a fresh context with the summary.

        Args:
            messages: The conversation messages list.

        Returns:
            A new messages list starting with the summary.
        """
        # Save transcript
        self._save_transcript(messages)

        # Build summarization prompt
        transcript_text = self._messages_to_text(messages)
        summary_response = self.provider.chat(
            system=(
                "You are a conversation summarizer. Summarize the following agent conversation, "
                "focusing on: (1) what was accomplished, (2) current state of work, "
                "(3) any open issues or next steps. Be concise but preserve key details."
            ),
            messages=[{"role": "user", "content": transcript_text}],
            tools=None,
            max_tokens=4000,
        )

        summary = summary_response.text()

        return [
            {"role": "user", "content": f"[Context was compressed to fit memory limits]\n\n{summary}"},
            {"role": "assistant", "content": "Understood. I have the summary of our conversation so far. What would you like to do next?"},
        ]

    def manual_compact(self, messages: list[dict], focus: str = "") -> list[dict]:
        """Layer 3: Agent-triggered compact with optional focus area.

        Same as auto_compact but lets the agent specify what to focus on.

        Args:
            messages: The conversation messages list.
            focus: Optional focus area for the summary.

        Returns:
            A new messages list starting with the focused summary.
        """
        self._save_transcript(messages)

        transcript_text = self._messages_to_text(messages)

        focus_instruction = ""
        if focus:
            focus_instruction = f"\n\nSpecial focus on: {focus}"

        summary_response = self.provider.chat(
            system=(
                "You are a conversation summarizer. Summarize the following agent conversation, "
                "focusing on: (1) what was accomplished, (2) current state of work, "
                "(3) any open issues or next steps. Be concise but preserve key details."
                + focus_instruction
            ),
            messages=[{"role": "user", "content": transcript_text}],
            tools=None,
            max_tokens=4000,
        )

        summary = summary_response.text()

        return [
            {"role": "user", "content": f"[Context was compressed (manual, focus: {focus or 'general'})]\n\n{summary}"},
            {"role": "assistant", "content": "Understood. I have the refreshed summary. What would you like to do next?"},
        ]

    def should_compact(self, messages: list[dict]) -> bool:
        """Check if the messages list has exceeded the token threshold."""
        return self.estimate_tokens(messages) > self.threshold

    @staticmethod
    def estimate_tokens(messages: list[dict]) -> int:
        """Rough token estimate: ~4 chars per token.

        Args:
            messages: The conversation messages list.

        Returns:
            Estimated token count.
        """
        text = json.dumps(messages, default=str, ensure_ascii=False)
        return len(text) // 4

    # -- Helpers --

    def _save_transcript(self, messages: list[dict]) -> Path:
        """Save the full transcript to disk before compaction."""
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.transcript_dir / f"transcript_{timestamp}.json"
        path.write_text(json.dumps(messages, indent=2, ensure_ascii=False, default=str))
        logger.info(f"Saved transcript to {path}")
        return path

    @staticmethod
    def _messages_to_text(messages: list[dict]) -> str:
        """Convert messages list to readable text for summarization."""
        parts = []
        for msg in messages:
            role = msg.get("role", "?")
            content = msg.get("content", "")
            if isinstance(content, str):
                parts.append(f"[{role}]: {content}")
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        btype = block.get("type", "?")
                        if btype == "text":
                            parts.append(f"[{role}]: {block['text']}")
                        elif btype == "tool_use":
                            parts.append(f"[{role}]: > {block.get('name', '?')}({json.dumps(block.get('input', {}), ensure_ascii=False)})")
                        elif btype == "tool_result":
                            parts.append(f"[tool_result]: {block.get('content', '')[:500]}")
                        else:
                            parts.append(f"[{role}]: ({btype})")
                    else:
                        parts.append(f"[{role}]: {str(block)[:200]}")
        return "\n".join(parts)
