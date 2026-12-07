"""One episode: the simulated caller and the agent talk until the call ends.

The loop has the same shape as ``eval.runner.drive_journey`` (greeting, then
user turn / agent reply until a hang-up or the turn budget) but lives here:
``drive_journey`` is tied to the playbook's ``PersonaSpec`` and an in-band
end token, while VoiceEnv ends on the ``end_call`` tool and logs every move.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Literal

from .events import EpisodeLog
from .sim import Conversation, SimulatedUser, UserTurn
from .spec import Budgets
from .transports import InfraError, Transport

EndReason = Literal[
    "user_ended",
    "agent_ended",
    "max_turns",
    "timeout",
    "inactivity",
    "infra_error",
    "agent_error",
]

#: Silent caller turns in a row that end a text episode: on text the agent
#: never speaks unprompted, so listening twice means the call has stalled.
MAX_SILENT_TURNS = 2


@dataclass
class EpisodeOutcome:
    """How the conversation went; scoring reads the event log, not this."""

    end_reason: EndReason
    conversation: Conversation = field(default_factory=list)
    turns: int = 0
    error: str | None = None


async def run_episode(
    transport: Transport, user: SimulatedUser, log: EpisodeLog, budgets: Budgets
) -> EpisodeOutcome:
    """Drive one conversation within ``budgets`` and log how it ended."""
    outcome = EpisodeOutcome(end_reason="max_turns")
    try:
        async with asyncio.timeout(budgets.max_duration_s):
            await _converse(transport, user, log, budgets.max_turns, outcome)
    except TimeoutError:
        outcome.end_reason = "timeout"
    except InfraError as exc:
        outcome.end_reason, outcome.error = "infra_error", str(exc)
    except Exception as exc:  # noqa: BLE001 - a crashing agent fails its trial
        outcome.end_reason = "agent_error"
        outcome.error = f"{type(exc).__name__}: {exc}"
    log.emit(
        "transport",
        "episode_end",
        {"end_reason": outcome.end_reason, "turns": outcome.turns},
    )
    return outcome


async def _converse(
    transport: Transport,
    user: SimulatedUser,
    log: EpisodeLog,
    max_turns: int,
    outcome: EpisodeOutcome,
) -> None:
    talk = outcome.conversation
    talk.append({"role": "agent", "content": await transport.start()})
    silent = 0
    while outcome.turns < max_turns:
        move = await _caller_move(user, talk)
        if move.action == "end_call":
            if move.text:  # say goodbye first so the agent's closing runs
                await _exchange(transport, move.text, outcome)
            log.emit("user", "end_call", {})
            outcome.end_reason = "user_ended"
            return
        if move.action == "keep_listening" or not move.text.strip():
            log.emit("user", "keep_listening", {})
            silent += 1
            if silent >= MAX_SILENT_TURNS:
                outcome.end_reason = "inactivity"
                return
            continue
        silent = 0
        await _exchange(transport, move.text, outcome)
        if transport.ended:
            outcome.end_reason = "agent_ended"
            return


async def _caller_move(user: SimulatedUser, talk: Conversation) -> UserTurn:
    """The caller's next move; a failing user LLM is infrastructure, not agent."""
    try:
        return await user.next_turn(talk)
    except Exception as exc:  # re-raised as InfraError
        raise InfraError(f"user simulator failed: {exc}") from exc


async def _exchange(transport: Transport, text: str, outcome: EpisodeOutcome) -> None:
    outcome.conversation.append({"role": "user", "content": text})
    reply = await transport.send(text)
    outcome.conversation.append({"role": "agent", "content": reply})
    outcome.turns += 1
