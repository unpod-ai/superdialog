"""The ``text`` transport: a ConversationEndpoint, logged turn by turn."""

import time
from collections.abc import Awaitable
from typing import Any

import httpx

from superdialog.eval.endpoints.base import ConversationEndpoint

from ..events import EpisodeLog
from . import AgentEvent, InfraError

# Statuses that mean the endpoint, not the agent, is at fault.
_INFRA_STATUSES = frozenset({401, 403, 404, 502, 503, 504})


class TextTransport:
    """Drives a :class:`ConversationEndpoint` and writes every turn to ``log``.

    An endpoint that also offers ``drain_events() -> list[AgentEvent]`` (the
    superdialog adapter does, for ``InProcessPlaybook``) has its tool and
    state events logged between the user turn and the agent's reply.
    Connection failures and auth/gateway statuses raise :class:`InfraError`.
    """

    def __init__(self, endpoint: ConversationEndpoint, log: EpisodeLog) -> None:
        self.endpoint = endpoint
        self.log = log

    @property
    def ended(self) -> bool:
        """True once the endpoint reports the call has ended (duck-typed)."""
        return bool(getattr(self.endpoint, "ended", False))

    async def start(self) -> str:
        """Fetch the agent's greeting."""
        self.log.emit("transport", "connected", {"transport": "text"})
        return await self._agent_turn(self.endpoint.start())

    async def send(self, text: str) -> str:
        """Log the caller's turn, then return and log the agent's reply."""
        self.log.emit("user", "utterance", {"text": text})
        return await self._agent_turn(self.endpoint.turn(text))

    async def _agent_turn(self, call: Awaitable[str]) -> str:
        started = time.perf_counter()
        try:
            reply = await call
        except httpx.TransportError as exc:
            raise InfraError(f"endpoint unreachable: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in _INFRA_STATUSES:
                raise InfraError(f"endpoint refused: {exc}") from exc
            raise
        latency_ms = (time.perf_counter() - started) * 1000
        for actor, kind, payload in self._drain():
            self.log.emit(actor, kind, payload)
        self.log.emit(
            "agent", "utterance", {"text": reply or "", "latency_ms": latency_ms}
        )
        return reply or ""

    def _drain(self) -> list[AgentEvent]:
        drain: Any = getattr(self.endpoint, "drain_events", None)
        return list(drain()) if callable(drain) else []
