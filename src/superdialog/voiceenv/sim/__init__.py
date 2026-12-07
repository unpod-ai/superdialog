"""Simulated callers: goal-driven (LLM) and scripted (replayed turns)."""

from dataclasses import dataclass
from typing import Literal, Protocol

UserAction = Literal["speak", "end_call", "keep_listening"]


@dataclass(frozen=True)
class UserTurn:
    """One caller move: say ``text``, hang up, or stay silent and listen.

    ``end_call`` may carry a goodbye in ``text``; the episode sends it before
    hanging up so the agent's own closing logic still runs.
    """

    text: str
    action: UserAction = "speak"


Conversation = list[dict[str, str]]
"""The episode so far: ``{"role": "agent" | "user", "content": str}`` items."""


class SimulatedUser(Protocol):
    """Anything that produces the caller's next move from the conversation."""

    async def next_turn(self, conversation: Conversation) -> UserTurn:
        """Return the caller's reply to the conversation so far."""
        ...
