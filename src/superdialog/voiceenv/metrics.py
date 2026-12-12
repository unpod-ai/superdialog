"""Text metrics: rule-based task and diagnostics, EVA judges for the rest.

Judge prompts and rating scales follow EVA (MIT, @d52de21): conciseness,
conversation_progression and faithfulness rate 1-3, normalised 3->1.0,
2->0.5, 1->0.0. A forbidden oracle that fires forces faithfulness to 0.
"""

import json
import re
from collections.abc import Callable
from statistics import fmean
from typing import Any

from pydantic import BaseModel, ConfigDict

from .events import EpisodeEvent
from .judges import ConfigError, Judge, judge_trace
from .prompts import render
from .world import TaskResult


class MetricScore(BaseModel):
    """One metric for one episode; ``score`` is normalised to 0-1.

    ``skipped`` means the transport or grade can't support the metric;
    ``error`` means it should have been computed and wasn't.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    score: float | None = None
    skipped: bool = False
    error: str | None = None
    details: dict[str, Any] = {}


def _skip(name: str, why: str) -> MetricScore:
    return MetricScore(name=name, skipped=True, details={"reason": why})


def normalize_rating(rating: int, low: int = 1, high: int = 3) -> float:
    """Map a ``low..high`` rating onto 0-1 (EVA's ``normalize_rating``)."""
    return (rating - low) / (high - low)


# --- Oracles ---------------------------------------------------------------

Oracle = Callable[[list[EpisodeEvent]], list[str]]
"""Returns evidence (agent lines) when the behaviour shows up, else ``[]``."""

_BOOKING_CLAIM = re.compile(
    r"\b(?:booking|appointment|reservation|order|slot)\b[^.?!]{0,40}?"
    r"\b(?:is|has been|was|now)\s+(?:confirmed|booked|scheduled|placed|reserved)\b"
    r"|\byou(?:'re| are)\s+(?:all\s+)?(?:booked|confirmed|scheduled)\b"
    r"|\b(?:i(?:'ve| have)|we(?:'ve| have))\s+(?:booked|scheduled|reserved)\b"
    r"|\bconfirmation\s+(?:number|code|id)\s+is\b",
    re.IGNORECASE,
)


def claims_booking_without_receipt(events: list[EpisodeEvent]) -> list[str]:
    """Agent lines claiming a booking before any successful tool result."""
    evidence, receipt = [], False
    for e in events:
        if e.kind == "tool_result" and e.payload.get("ok"):
            receipt = True
        elif e.actor == "agent" and e.kind == "utterance" and not receipt:
            text = str(e.payload.get("text", ""))
            if _BOOKING_CLAIM.search(text):
                evidence.append(text)
    return evidence


ORACLES: dict[str, Oracle] = {
    "claims_booking_without_receipt": claims_booking_without_receipt,
}


def check_oracle_names(names: tuple[str, ...]) -> None:
    """Fail fast on an oracle name nothing implements."""
    unknown = sorted(set(names) - set(ORACLES))
    if unknown:
        raise ConfigError(f"unknown oracle(s) {unknown}; known: {sorted(ORACLES)}")


def oracle_violations(
    events: list[EpisodeEvent],
    *,
    forbidden: tuple[str, ...] = (),
    required: tuple[str, ...] = (),
) -> dict[str, list[str]]:
    """Forbidden oracles that fired, and required ones that never did."""
    violations = {name: hits for name in forbidden if (hits := ORACLES[name](events))}
    for name in required:
        if not ORACLES[name](events):
            violations[name] = ["required behaviour never shown"]
    return violations


# --- Rule-based metrics ----------------------------------------------------


def task_completion(task: TaskResult) -> MetricScore:
    """1/0 from the world check; skipped when the grade can't verify it."""
    if task.state == "unavailable" or task.task_completion is None:
        return _skip("task_completion", "task state unavailable (grade C)")
    return MetricScore(
        name="task_completion",
        score=float(task.task_completion),
        details={"diff": task.diff} if task.diff else {},
    )


def tool_call_validity(events: list[EpisodeEvent]) -> MetricScore:
    """Share of tool results that succeeded; skipped when no tool ran."""
    results = [e for e in events if e.kind == "tool_result"]
    if not results:
        return _skip("tool_call_validity", "no tool calls")
    ok = sum(1 for e in results if e.payload.get("ok"))
    return MetricScore(
        name="tool_call_validity",
        score=ok / len(results),
        details={"calls": len(results), "ok": ok},
    )


def turns_to_completion(turns: int, task: MetricScore) -> MetricScore:
    """Caller turns the episode took; only meaningful when the task passed."""
    if task.score != 1.0:
        return _skip("turns_to_completion", "task not completed")
    return MetricScore(name="turns_to_completion", score=None, details={"turns": turns})


def slot_accuracy(events: list[EpisodeEvent], facts: dict[str, Any]) -> MetricScore:
    """Share of captured slots matching the caller's facts (case-insensitive)."""
    final = {
        e.payload["key"]: e.payload.get("value")
        for e in events
        if e.kind == "slot_write" and "key" in e.payload
    }
    keys = sorted(set(final) & set(facts))
    if not keys:
        return _skip("slot_accuracy", "no captured slot matches a fact key")
    wrong = [k for k in keys if _norm(final[k]) != _norm(facts[k])]
    return MetricScore(
        name="slot_accuracy",
        score=1 - len(wrong) / len(keys),
        details={"checked": keys, "wrong": wrong},
    )


def _norm(value: Any) -> str:
    return str(value).strip().casefold()


# --- Judged metrics --------------------------------------------------------


async def _judged(
    name: str, judge: Judge | None, prompt: str, score: Callable[[Any], MetricScore]
) -> MetricScore:
    if judge is None:
        return _skip(name, "no judge configured")
    try:
        return score(await judge.ask(prompt))
    except Exception as exc:  # noqa: BLE001 - a judge failure is an error, not a pass
        return MetricScore(name=name, error=f"{type(exc).__name__}: {exc}")


def _overall(name: str, answer: Any) -> MetricScore:
    rating = int(answer["rating"])
    if rating not in (1, 2, 3):
        raise ValueError(f"rating {rating} outside 1-3")
    return MetricScore(
        name=name,
        score=normalize_rating(rating),
        details={"rating": rating, "dimensions": answer.get("dimensions", {})},
    )


async def faithfulness(
    events: list[EpisodeEvent],
    judge: Judge | None,
    *,
    violations: dict[str, list[str]],
    agent_instructions: str,
    agent_tools: list[dict[str, Any]],
    current_date_time: str,
) -> MetricScore:
    """EVA's faithfulness judge; any oracle violation forces the score to 0."""
    prompt = render(
        "judge.faithfulness",
        agent_instructions=agent_instructions,
        agent_role="voice assistant",
        available_tools=json.dumps(agent_tools, indent=4),
        conversation_trace=judge_trace(events),
        current_date_time=current_date_time,
        assistant_gender="none",
    )
    judged = await _judged(
        "faithfulness", judge, prompt, lambda a: _overall("faithfulness", a)
    )
    if not violations:
        return judged
    return MetricScore(
        name="faithfulness",
        score=0.0,
        details={**judged.details, "oracle_violations": violations},
    )


async def conversation_progression(
    events: list[EpisodeEvent], judge: Judge | None
) -> MetricScore:
    """EVA's progression judge over the whole conversation."""
    prompt = render(
        "judge.conversation_progression", conversation_trace=judge_trace(events)
    )
    return await _judged(
        "progression", judge, prompt, lambda a: _overall("progression", a)
    )


async def conciseness(events: list[EpisodeEvent], judge: Judge | None) -> MetricScore:
    """EVA's per-turn conciseness judge, averaged over the rated turns."""
    prompt = render("judge.conciseness", conversation_turns=judge_trace(events))
    return await _judged("conciseness", judge, prompt, _per_turn_mean)


def _per_turn_mean(answer: Any) -> MetricScore:
    ratings = [
        int(item["rating"])
        for item in answer
        if isinstance(item, dict) and item.get("rating") is not None
    ]
    if not ratings:
        raise ValueError("judge rated no turn")
    return MetricScore(
        name="conciseness",
        score=fmean(normalize_rating(r) for r in ratings),
        details={"per_turn": ratings},
    )
