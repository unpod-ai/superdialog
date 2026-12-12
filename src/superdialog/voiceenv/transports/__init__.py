"""Transports carry one episode between the simulated caller and the agent."""

from typing import Any, Protocol

from ..events import Actor


class InfraError(RuntimeError):
    """The agent could not be reached: an infrastructure fault, not a failure."""


AgentEvent = tuple[Actor, str, dict[str, Any]]
"""``(actor, kind, payload)`` for an event the agent side observed."""


class Transport(Protocol):
    """One episode's connection to the agent under test."""

    @property
    def ended(self) -> bool:
        """True once the agent has ended the call."""
        ...

    async def start(self) -> str:
        """Connect and return the agent's opening line."""
        ...

    async def send(self, text: str) -> str:
        """Send one caller turn and return the agent's reply."""
        ...
