"""Todo manager for agent planning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class TodoItem:
    """A single todo item with content, priority, and completion status."""
    content: str
    priority: Literal["high", "medium", "low"] = "medium"
    completed: bool = False


class TodoManager:
    """Persistent TODO list for agent planning.

    Stores todos in a JSON file and provides methods for adding, completing,
    listing, and generating nag reminders for unfinished items.

    Usage:
        todos = TodoManager(Path(".todos.json"))
        todos.add("Fix login bug", "high")
        todos.add("Update docs", "low")
        print(todos.nag_reminder())
    """

    def __init__(self, storage_path: Path = Path(".todos.json")):
        self.storage_path = storage_path
        self._items: list[TodoItem] = self._load()

    # -- Public API --

    def add(self, content: str, priority: str = "medium") -> str:
        """Add a new todo item.

        Args:
            content: Description of the task.
            priority: "high", "medium", or "low".

        Returns:
            Confirmation message with the new item's index.
        """
        if priority not in ("high", "medium", "low"):
            return f"Error: Invalid priority '{priority}'. Use high/medium/low."
        item = TodoItem(content=content, priority=priority)
        self._items.append(item)
        self._save()
        idx = len(self._items) - 1
        return f"Added [{idx}] ({priority}): {content}"

    def complete(self, index: int) -> str:
        """Mark a todo item as completed.

        Args:
            index: Zero-based index of the item.

        Returns:
            Confirmation message.
        """
        if index < 0 or index >= len(self._items):
            return f"Error: Index {index} out of range (0-{len(self._items) - 1})"
        self._items[index].completed = True
        self._save()
        return f"Completed [{index}]: {self._items[index].content}"

    def list(self) -> str:
        """Return a formatted list of all todo items."""
        if not self._items:
            return "No todos."
        lines = []
        for i, item in enumerate(self._items):
            status = "[x]" if item.completed else "[ ]"
            prio = {"high": "!!!", "medium": "!! ", "low": "!  "}.get(item.priority, "   ")
            lines.append(f"  [{i}] {status} {prio} {item.content}")
        return "TODOs:\n" + "\n".join(lines)

    def nag_reminder(self) -> str:
        """Return a summary of unfinished tasks, suitable for injecting into system prompt.

        Returns:
            Empty string if all done, otherwise a compact reminder.
        """
        open_items = [item for item in self._items if not item.completed]
        if not open_items:
            return ""
        lines = [f"[!] You have {len(open_items)} unfinished task(s):"]
        for item in open_items:
            prio = {"high": "!!!", "medium": "!!", "low": "!"}.get(item.priority, "  ")
            lines.append(f"  {prio} {item.content}")
        return "\n".join(lines)

    # -- Persistence --

    def _load(self) -> list[TodoItem]:
        """Load todos from the storage file."""
        if not self.storage_path.exists():
            return []
        try:
            data = json.loads(self.storage_path.read_text())
            return [TodoItem(**item) for item in data]
        except (json.JSONDecodeError, TypeError, KeyError):
            return []

    def _save(self) -> None:
        """Save todos to the storage file."""
        data = [asdict(item) for item in self._items]
        self.storage_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
