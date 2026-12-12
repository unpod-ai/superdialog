"""Simulation validators: keep a misbehaving caller from failing the agent.

Ported from ServiceNow EVA (MIT) src/eva/metrics/validation/@d52de21:
``conversation_valid_end`` and ``user_behavioral_fidelity``.
Changes: valid_end reads VoiceEnv's end reason instead of EVA's events file,
and also accepts ``agent_ended`` (our agents hang up; EVA's never do).
"""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .episode import EndReason
from .events import EpisodeEvent
from .judges import Judge, judge_trace
from .prompts import render
from .sim.adaptive import system_prompt
from .spec import EpisodeSpec

#: Re-runs after the first attempt before an episode is INVALID_SIMULATION.
MAX_RERUNS = 2

VALID_END_REASONS: frozenset[EndReason] = frozenset({"user_ended", "agent_ended"})

_CONVERSATION_END: dict[str, str] = {
    "user_ended": "the user calling the end_call tool.",
    "agent_ended": "the agent ending the call.",
    "timeout": (
        "a system timeout - the conversation exceeded the allowed time limit. "
        "The user did NOT end the call; the system terminated the conversation."
    ),
    "inactivity": (
        "an inactivity timeout - neither the user nor the agent spoke for an "
        "extended period. The user did NOT end the call; the system terminated "
        "the conversation due to silence."
    ),
    "max_turns": (
        "the turn limit - the system stopped the conversation. The user did NOT "
        "end the call."
    ),
}


@dataclass(frozen=True)
class Verdict:
    """One validator's result for one attempt."""

    name: str
    valid: bool
    details: dict[str, Any]


def conversation_valid_end(end_reason: EndReason) -> Verdict:
    """Valid when the call reached a definitive end, not a budget or timeout."""
    return Verdict(
        "conversation_valid_end",
        end_reason in VALID_END_REASONS,
        {"end_reason": end_reason},
    )


async def user_behavioral_fidelity(
    spec: EpisodeSpec,
    events: list[EpisodeEvent],
    end_reason: EndReason,
    judge: Judge,
    *,
    write_tools: list[dict[str, Any]] | None = None,
) -> Verdict:
    """EVA's judge: did the caller stick to its goal and decision tree?

    Rating 1 is faithful, 0 is a corrupted simulation. A judge error counts
    as invalid, so a broken judge can't wave a bad simulation through.
    """
    user_turns = "\n".join(
        f"- {e.payload.get('text', '')}"
        for e in events
        if e.actor == "user" and e.kind == "utterance"
    )
    evidence = render(
        "pipeline.conversation_evidence",
        conversation_trace=judge_trace(events),
        intended_user_turns=user_turns,
    )
    prompt = render(
        "judge.user_behavioral_fidelity",
        conversation_evidence=evidence,
        modification_tools=json.dumps(write_tools or [], indent=2),
        conversation_end=_CONVERSATION_END.get(end_reason, "an unknown reason."),
        user_simulator_instructions=system_prompt(spec.user, spec.clock),
        language_display_name=spec.user.persona.language,
        user_gender="none",
    )
    try:
        answer = await judge.ask(prompt)
        rating = int(answer["rating"])
    except Exception as exc:  # noqa: BLE001 - a broken judge must not pass
        return Verdict(
            "user_behavioral_fidelity", False, {"error": f"{type(exc).__name__}"}
        )
    return Verdict(
        "user_behavioral_fidelity",
        rating == 1,
        {"rating": rating, "analysis": answer.get("corruption_analysis", {})},
    )


@dataclass(frozen=True)
class Validated[T]:
    """The accepted attempt, or the last one when every attempt was invalid."""

    attempt: T
    attempts: int
    verdicts: tuple[Verdict, ...]

    @property
    def invalid_simulation(self) -> bool:
        """True when every attempt failed validation: INVALID_SIMULATION."""
        return not all(v.valid for v in self.verdicts)


async def run_validated[T](
    run_attempt: Callable[[int], Awaitable[T]],
    validate: Callable[[T], Awaitable[list[Verdict]]],
    *,
    max_reruns: int = MAX_RERUNS,
) -> Validated[T]:
    """Run an attempt, re-running up to ``max_reruns`` times until it is valid.

    ``run_attempt`` gets the attempt number (0 first) so each attempt can
    keep its own log.
    """
    for number in range(max_reruns + 1):
        attempt = await run_attempt(number)
        verdicts = tuple(await validate(attempt))
        if all(v.valid for v in verdicts):
            break
    return Validated(attempt, number + 1, verdicts)
