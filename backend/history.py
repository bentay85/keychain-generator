"""Undo / redo history of image states."""

from __future__ import annotations

import logging
from typing import Generic, TypeVar

logger = logging.getLogger("keychain_generator.history")

T = TypeVar("T")


class History(Generic[T]):
    """A linear undo history that keeps the last ``max_actions`` actions
    (plus the state before them). ``pos`` indexes the current state (-1 when
    empty); pushing drops any redo branch."""

    def __init__(self, max_actions: int) -> None:
        self.max_actions = max_actions
        self.states: list[T] = []
        self.pos = -1

    @property
    def current(self) -> T | None:
        return self.states[self.pos] if self.pos >= 0 else None

    @property
    def steps_back(self) -> int:
        """How many undo steps are still available."""
        return self.pos

    @property
    def can_undo(self) -> bool:
        return self.pos > 0

    @property
    def can_redo(self) -> bool:
        return self.pos < len(self.states) - 1

    def reset(self, state: T) -> None:
        """Start over with a single state."""
        self.states = [state]
        self.pos = 0

    def push(self, state: T) -> int:
        """Append a state after the current one. Returns how many of the
        oldest states were trimmed."""
        self.states = self.states[: self.pos + 1]
        self.states.append(state)
        overflow = max(0, len(self.states) - (self.max_actions + 1))
        if overflow:
            del self.states[:overflow]
            logger.debug("history: trimmed %d oldest state(s)", overflow)
        self.pos = len(self.states) - 1
        return overflow

    def forget_oldest(self) -> bool:
        """Drop the oldest state, but never the current one or the one before it."""
        if self.pos < 2:
            return False
        del self.states[0]
        self.pos -= 1
        return True

    def undo(self) -> bool:
        if not self.can_undo:
            return False
        self.pos -= 1
        return True

    def redo(self) -> bool:
        if not self.can_redo:
            return False
        self.pos += 1
        return True
