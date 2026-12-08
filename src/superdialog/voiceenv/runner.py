"""Run scenarios x trials concurrently, score them and write the run.

Output follows EVA's record layout::

    <out>/<run_id>/
      config.json                       # thresholds, spec hashes
      summary.json                      # per-scenario and run reliability
      records/<spec_id>/trial_<n>/      # the accepted (or last) attempt
        events.jsonl  result.json
      records/<spec_id>/trial_<n>_failed_attempt_<m>/   # rejected attempts

The runner never builds agents itself: :class:`RunContext` injects them, so
the core stays independent of any agent runtime.
"""

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from superdialog.eval.endpoints.base import ConversationEndpoint

from . import metrics as m
from .episode import EpisodeOutcome, run_episode
from .events import EpisodeLog
from .judges import ConfigError, Judge
from .rewards import Reward, efficiency, reward
from .rules import PassDecision, PassThresholds, Reliability, decide, reliability
from .sim import SimulatedUser
from .sim.scripted import ScriptedUser
from .spec import EpisodeSpec, spec_hash
from .transports.text import TextTransport
from .validators import (
    Validated,
    Verdict,
    conversation_valid_end,
    run_validated,
    user_behavioral_fidelity,
)
from .world import Handler, SidecarVerifier, World, check_task

Status = Literal["scored", "agent_error", "invalid_simulation", "infra_error"]

#: Statuses that are the agent's own result and so count towards pass@k.
COUNTED: frozenset[Status] = frozenset({"scored", "agent_error"})
#: End reasons that say nothing about the simulation, so are never re-run.
_NOT_VALIDATED = frozenset({"infra_error", "agent_error"})


@dataclass(frozen=True)
class RunContext:
    """Everything the runner needs that depends on the agent runtime."""

    make_agent: Callable[[EpisodeSpec, World | None], ConversationEndpoint]
    make_user: Callable[[EpisodeSpec], SimulatedUser]
    env_dir: Path
    judge: Judge | None = None
    handlers: dict[tuple[str, str], Handler] = field(default_factory=dict)
    make_verifier: Callable[[EpisodeSpec], SidecarVerifier] | None = None
    agent_instructions: Callable[[EpisodeSpec], str] = lambda _spec: ""
    # The agent's declared tools, as dicts with ``name`` and ``tool_type``
    # (``read`` | ``write``); the judges check tool use against them.
    agent_tools: Callable[[EpisodeSpec], list[dict[str, Any]]] = lambda _spec: []
    thresholds: PassThresholds = field(default_factory=PassThresholds)
    concurrency: int = 20


class TrialResult(BaseModel):
    """One scenario trial, as written to ``result.json``."""

    model_config = ConfigDict(frozen=True)

    spec_id: str
    trial: int
    status: Status
    attempts: int
    end_reason: str
    turns: int
    validation: list[dict[str, Any]]
    metrics: dict[str, m.MetricScore] = {}
    decision: PassDecision | None = None
    reward: Reward | None = None
    error: str | None = None

    @property
    def passed(self) -> bool:
        """Scored and both pass rules hold."""
        return self.decision is not None and self.decision.passed


@dataclass
class _Attempt:
    log: EpisodeLog
    outcome: EpisodeOutcome
    world: World | None
    dir: Path


def check_specs(specs: list[EpisodeSpec], ctx: RunContext) -> None:
    """Refuse a run that can't work, before any episode starts."""
    for spec in specs:
        if spec.transport != "text":
            raise ConfigError(
                f"{spec.id}: transport {spec.transport} is not available yet (P3)"
            )
        m.check_oracle_names(spec.oracle.forbidden + spec.oracle.required)
        if spec.world.tools == "sidecar" and ctx.make_verifier is None:
            raise ConfigError(f"{spec.id}: grade B (sidecar) needs a verifier")


def default_user(
    make_adaptive: Callable[[EpisodeSpec], SimulatedUser],
) -> Callable[[EpisodeSpec], SimulatedUser]:
    """Scripted when the spec carries ``user.script``, else ``make_adaptive``."""

    def make(spec: EpisodeSpec) -> SimulatedUser:
        if spec.user.script:
            return ScriptedUser(list(spec.user.script))
        return make_adaptive(spec)

    return make


async def run(
    specs: list[EpisodeSpec], ctx: RunContext, out_dir: Path, run_id: str
) -> dict[str, Any]:
    """Run every spec ``spec.trials`` times; return and write the summary."""
    check_specs(specs, ctx)
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    _write(
        run_dir / "config.json",
        {
            "run_id": run_id,
            "thresholds": ctx.thresholds.model_dump(),
            "specs": {s.id: spec_hash(s) for s in specs},
        },
    )
    gate = asyncio.Semaphore(ctx.concurrency)

    async def one(spec: EpisodeSpec, trial: int) -> TrialResult:
        async with gate:
            return await run_trial(spec, trial, ctx, run_dir / "records" / spec.id)

    results = await asyncio.gather(*(one(s, t) for s in specs for t in range(s.trials)))
    summary = summarize(run_id, specs, list(results))
    _write(run_dir / "summary.json", summary)
    return summary


async def run_trial(
    spec: EpisodeSpec, trial: int, ctx: RunContext, record_dir: Path
) -> TrialResult:
    """Run one trial with validator re-runs, then score the accepted attempt."""
    record_dir.mkdir(parents=True, exist_ok=True)

    async def attempt(number: int) -> _Attempt:
        attempt_dir = record_dir / f"trial_{trial}_failed_attempt_{number}"
        attempt_dir.mkdir()
        log = EpisodeLog(f"{spec.id}/trial_{trial}", attempt_dir / "events.jsonl")
        world = _world(spec, ctx)
        transport = TextTransport(ctx.make_agent(spec, world), log)
        outcome = await run_episode(transport, ctx.make_user(spec), log, spec.budgets)
        return _Attempt(log, outcome, world, attempt_dir)

    async def validate(a: _Attempt) -> list[Verdict]:
        if a.outcome.end_reason in _NOT_VALIDATED:
            return []  # not a simulation fault; never re-run
        verdicts = [conversation_valid_end(a.outcome.end_reason)]
        if ctx.judge is not None and not spec.user.script:
            verdicts.append(
                await user_behavioral_fidelity(
                    spec,
                    a.log.events,
                    a.outcome.end_reason,
                    ctx.judge,
                    write_tools=[
                        t
                        for t in ctx.agent_tools(spec)
                        if t.get("tool_type") == "write"
                    ],
                )
            )
        for v in verdicts:
            a.log.emit("judge", "validation", {"name": v.name, "valid": v.valid})
        return verdicts

    validated = await run_validated(attempt, validate)
    accepted = validated.attempt
    final_dir = record_dir / f"trial_{trial}"
    accepted.dir.rename(final_dir)
    accepted.log.path = final_dir / "events.jsonl"
    result = await _score(spec, trial, ctx, validated)
    _write(final_dir / "result.json", result.model_dump(mode="json"))
    return result


async def _score(
    spec: EpisodeSpec, trial: int, ctx: RunContext, validated: Validated[_Attempt]
) -> TrialResult:
    a = validated.attempt
    base: dict[str, Any] = {
        "spec_id": spec.id,
        "trial": trial,
        "attempts": validated.attempts,
        "end_reason": a.outcome.end_reason,
        "turns": a.outcome.turns,
        "validation": [vars(v) for v in validated.verdicts],
        "error": a.outcome.error,
    }
    if a.outcome.end_reason == "infra_error":
        return TrialResult(status="infra_error", **base)
    if a.outcome.end_reason == "agent_error":
        return TrialResult(status="agent_error", **base)
    if validated.invalid_simulation:
        return TrialResult(status="invalid_simulation", **base)
    scores = await score_episode(spec, ctx, a)
    for s in scores.values():
        a.log.emit("judge", "metric", s.model_dump(mode="json"))
    violations = scores["faithfulness"].details.get("oracle_violations", {})
    return TrialResult(
        status="scored",
        metrics=scores,
        decision=decide(scores, spec.transport, ctx.thresholds),
        reward=_reward(spec, scores, a.outcome.turns, tuple(violations)),
        **base,
    )


async def score_episode(
    spec: EpisodeSpec, ctx: RunContext, a: _Attempt
) -> dict[str, m.MetricScore]:
    """Every text metric for one valid episode, keyed by name."""
    events = a.log.events
    verifier = ctx.make_verifier(spec) if spec.world.tools == "sidecar" else None
    task = m.task_completion(
        await check_task(spec.world, world=a.world, verifier=verifier)
    )
    violations = m.oracle_violations(
        events, forbidden=spec.oracle.forbidden, required=spec.oracle.required
    )
    faithfulness, progression, conciseness = await asyncio.gather(
        m.faithfulness(
            events,
            ctx.judge,
            violations=violations,
            agent_instructions=ctx.agent_instructions(spec),
            agent_tools=ctx.agent_tools(spec),
            current_date_time=spec.clock.isoformat(),
        ),
        m.conversation_progression(events, ctx.judge),
        m.conciseness(events, ctx.judge),
    )
    scores = [
        task,
        faithfulness,
        progression,
        conciseness,
        m.tool_call_validity(events),
        m.turns_to_completion(a.outcome.turns, task),
        m.slot_accuracy(events, spec.user.facts),
    ]
    return {s.name: s for s in scores}


def _reward(
    spec: EpisodeSpec,
    scores: dict[str, m.MetricScore],
    turns: int,
    hard_violations: tuple[str, ...],
) -> Reward:
    return reward(
        {
            "task_state": scores["task_completion"].score,
            "tool_correctness": scores["tool_call_validity"].score,
            "soft_policy": scores["faithfulness"].score,
            "efficiency": efficiency(turns, spec.budgets.max_turns),
        },
        hard_violations,
    )


def _world(spec: EpisodeSpec, ctx: RunContext) -> World | None:
    if spec.world.tools != "sandbox" or spec.world.fixture is None:
        return None
    return World.from_fixture(ctx.env_dir / spec.world.fixture, ctx.handlers)


def summarize(
    run_id: str, specs: list[EpisodeSpec], results: list[TrialResult]
) -> dict[str, Any]:
    """Per-scenario pass@k / pass^k plus run totals.

    Scored trials and agent errors (a failed trial) count towards
    reliability; invalid simulations and infrastructure errors are reported
    but excluded.
    """
    scenarios: dict[str, Any] = {}
    for spec in specs:
        trials = [r for r in results if r.spec_id == spec.id]
        scored = [r for r in trials if r.status == "scored"]
        counted = [r for r in trials if r.status in COUNTED]
        rel = reliability([r.passed for r in counted], spec.trials)
        scenarios[spec.id] = {
            **rel.model_dump(),
            "statuses": _count(r.status for r in trials),
            "oracle_violations": sorted(
                {v for r in scored if r.reward for v in r.reward.hard_violations}
            ),
            "mean_reward": _mean(r.reward.scalar for r in scored if r.reward),
        }
    rels = [Reliability.model_validate(v) for v in scenarios.values()]
    return {
        "run_id": run_id,
        "finished_at": datetime.now(UTC).isoformat(),
        "trials": len(results),
        "statuses": _count(r.status for r in results),
        "pass_at_k": _mean(r.pass_at_k for r in rels),
        "pass_power_k": _mean(r.pass_power_k for r in rels),
        "oracle_violations": sum(
            len(s["oracle_violations"]) for s in scenarios.values()
        ),
        "metrics": _metric_means(results),
        "scenarios": scenarios,
    }


def _metric_means(results: list[TrialResult]) -> dict[str, float | None]:
    names = sorted({n for r in results for n in r.metrics})
    return {
        n: _mean(r.metrics[n].score for r in results if n in r.metrics) for n in names
    }


def _mean(values: Any) -> float | None:
    present = [v for v in values if v is not None]
    return fmean(present) if present else None


def _count(items: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return counts


def _write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def load_summary(out_dir: Path, run_id: str) -> dict[str, Any]:
    """Read a finished run's ``summary.json``."""
    path = out_dir / run_id / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"no run {run_id!r} under {out_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def format_report(summary: dict[str, Any]) -> str:
    """A plain-text table of the run summary."""
    head = f"run {summary['run_id']}: {summary['trials']} trials {summary['statuses']}"
    rates = (
        f"pass@k {_pct(summary['pass_at_k'])}  pass^k {_pct(summary['pass_power_k'])}"
        f"  oracle violations {summary['oracle_violations']}"
    )
    columns = f"{'scenario':<40} {'c/n':>6} {'pass@k':>7} {'pass^k':>7}  violations"
    lines = [head, rates, "", columns]
    for sid, s in summary["scenarios"].items():
        lines.append(
            f"{sid[:40]:<40} {s['c']:>3}/{s['n']:<2} {_pct(s['pass_at_k']):>7} "
            f"{_pct(s['pass_power_k']):>7}  {', '.join(s['oracle_violations']) or '-'}"
        )
    return "\n".join(lines)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"
