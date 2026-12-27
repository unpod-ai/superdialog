"""Offline replay test for decision models.

Runs a labelled set of decisions through one backend and scores it the way
production uses it: when any answer in a turn is unsure or failed, the whole turn
is *deferred* to the LLM verdict.

Labelled set: JSONL, one question per line::

    {"id": "w-001", "turn": "w-001",         # questions of one caller turn share it
     "slice": "interrupt", "lang": "en",     # one of SLICES
     "state": "user: ...\\nassistant: ...",   # masked transcript only
     "question": "...",                      # same text the decider sends
     "options": [{"id": "none", "description": "..."}, ...],
     "exit_ids": ["goodbye", "dnc"],         # interrupt, advance: these end the call
     "opt_out_ids": ["dnc"],                 # interrupt, advance: "don't call again"
     "extract": {"date": {"type": "string", "description": "..."}},  # optional
     "label": "none",                        # option id, or "true"/"false"
     "llm_answer": "none"}                   # optional: today's LLM verdict

``goodbye``, ``criterion`` and ``detail`` are yes/no questions and take no
``options``; a ``resolve`` item offers ``__none__`` like the decider does. ``turn`` is
optional (default: the item's own id). ``extract`` marks a step that collects
details: production leaves that turn to the LLM on a backend that cannot extract, so
the replay sends none of its questions except "goodbye". Leave it out to score only
the choice. Production does the same when the caller spoke twice before the agent
replied; leave such turns out of the set. Extracted values are not scored. A malformed item is refused, not skipped.

Two mistakes are allowed zero times, and are counted even when another question in
the same turn, or the decider's check for callers giving the agent orders, would
have sent it to the LLM:

* *false exit*: a sure answer that ends the call against its label;
* *missed opt-out*: a sure answer other than the opt-out the caller asked for.

Recordings: JSONL of ``{"key", "status", "body"}``. ``key`` is the SHA-256 of
the backend name plus the canonical request body, so a recording only answers
the exact request it was made for. A request with no recording stops the replay
with :class:`MissingRecording`; it is never scored and never a network call.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .decision import (
    NO_DETAIL_PROB,
    Decision,
    DecisionBackend,
    DecisionError,
    Option,
)

YES_NO_SLICES = {"goodbye", "criterion", "detail"}
# All but "goodbye" are asked together and make one verdict; "goodbye" is asked
# afterwards, to confirm. "resolve" is a look-up pick, "criterion" a flow node's,
# "detail" is "did the caller give or change a detail another step collects?".
SLICES = {"interrupt", "advance", "resolve"} | YES_NO_SLICES
EXIT_SLICES = {"interrupt", "advance"}  # choices that can end the call
ONCE_PER_TURN = {"interrupt", "advance", "detail", "goodbye"}
NO_PICK = "__none__"  # the look-up question's own "none of these"


def request_key(backend: str, body: Mapping[str, Any]) -> str:
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(f"{backend}\n{canon}".encode()).hexdigest()


class MissingRecording(LookupError):
    pass


NO_RESPONSE = 0  # recorded status of a call that timed out or lost its connection


def recorded_transport(
    backend: str, recordings: Iterable[Mapping[str, Any]]
) -> httpx.MockTransport:
    """httpx transport that answers only from recordings. Never touches the network."""
    table: dict[str, list[Mapping[str, Any]]] = {}
    for r in recordings:
        table.setdefault(r["key"], []).append(r)

    def handler(request: httpx.Request) -> httpx.Response:
        key = request_key(backend, json.loads(request.content))
        recs = table.get(key)
        if not recs:
            raise MissingRecording(f"no recording for request {key[:12]}")
        # Two turns can send the same request: answer in the recorded order.
        rec = recs.pop(0) if len(recs) > 1 else recs[0]
        if rec.get("status") == NO_RESPONSE:
            raise httpx.ReadTimeout("recorded: no response", request=request)
        return httpx.Response(int(rec.get("status", 200)), json=rec.get("body", {}))

    return httpx.MockTransport(handler)


class RecordingTransport(httpx.AsyncBaseTransport):
    """Pass requests to a real transport and keep every answer as a recording.

    For the approved live run only (it spends money and sends the masked state
    to the provider); the offline test never uses it.
    """

    def __init__(
        self, backend: str, inner: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.backend = backend
        self.inner = inner or httpx.AsyncHTTPTransport()
        self.recordings: list[dict[str, Any]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        key = request_key(self.backend, json.loads(request.content))
        try:
            resp = await self.inner.handle_async_request(request)
            raw = await resp.aread()
        except (httpx.TransportError, asyncio.CancelledError):
            self.recordings.append({"key": key, "status": NO_RESPONSE, "body": {}})
            raise
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            body = {}
        self.recordings.append(
            {
                "key": key,
                "status": resp.status_code,
                "body": body,
            }
        )
        return httpx.Response(resp.status_code, json=body)

    async def aclose(self) -> None:
        await self.inner.aclose()


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        if line.strip():
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("not a JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: {exc}") from None
            out.append(row)
    return out


def _item_problem(it: Mapping[str, Any]) -> str | None:
    for key in ("id", "slice", "state", "question", "label"):
        if not isinstance(it.get(key), str) or not it[key]:
            return f"{key!r} must be a non-empty string"
    if it["slice"] not in SLICES:
        return f"slice must be one of {sorted(SLICES)}"
    allowed = {"true", "false"}
    if it["slice"] not in YES_NO_SLICES:
        ids = [o["id"] for o in it["options"]]
        allowed = set(ids)
        if len(ids) < 2 or len(allowed) != len(ids):
            return "needs at least two options with different ids"
    if it["slice"] == "resolve" and NO_PICK not in allowed:
        return f"a resolve item needs the option {NO_PICK!r}"
    for key in ("label", "llm_answer"):
        if it.get(key) is not None and it[key] not in allowed:
            return f"{key} {it[key]!r} is not one of the answers"
    if it["slice"] in EXIT_SLICES:
        for key in ("exit_ids", "opt_out_ids"):
            if not isinstance(it.get(key), list) or not set(it[key]) <= allowed:
                return f"{key} must list the option ids (empty if there are none)"
        if not set(it["opt_out_ids"]) <= set(it["exit_ids"]):
            return "every opt_out_ids entry ends the call, so list it in exit_ids too"
    return None


def check_items(items: Iterable[Mapping[str, Any]]) -> None:
    """Raise ValueError on the first item the scorer could misread."""
    seen: set[Any] = set()
    states: dict[str, str] = {}
    for n, it in enumerate(items, 1):
        try:
            problem = _item_problem(it)
        except (AttributeError, KeyError, TypeError):
            problem = "malformed options, answers or ids"
        if problem is None:
            turn = str(it.get("turn") or it["id"])
            once = (turn, it["slice"]) if it["slice"] in ONCE_PER_TURN else None
            if it["id"] in seen:
                problem = "duplicate id"
            elif once in seen and once:
                problem = f"turn {turn!r} already has its {it['slice']} question"
            elif it["slice"] != "goodbye" and (
                states.setdefault(turn, it["state"]) != it["state"]
            ):
                problem = f"turn {turn!r} has another state: one caller turn per id"
            seen |= {it["id"], once}
        if problem:
            raise ValueError(f"item {n}: {problem}")


@dataclass
class ItemResult:
    id: str
    turn: str
    slice: str
    lang: str
    label: str
    branch: str | None
    prob: float | None
    error: str | None
    deferred: bool
    group: str  # accuracy is judged per group: slice, language, kind of label
    llm_correct: bool | None  # None when there is no llm_answer
    skipped: bool = False  # production sends nothing on this turn
    false_exit: bool = False
    missed_opt_out: bool = False
    # Only a sure answer tests the model; an unsure or failed one says nothing.
    tests_exit: bool = False  # it could have ended the call and should not
    tests_opt_out: bool = False
    latency_ms: float | None = None  # None when no request was made
    input_tokens: int = 0
    cost: float = 0.0

    @property
    def correct(self) -> bool | None:
        """The model's own answer; None when the LLM decides instead."""
        if self.slice == "detail" and self.label == "true" and self.error is None:
            return None if self.skipped else self.hands_over
        return None if self.deferred else self.branch == self.label

    @property
    def hands_over(self) -> bool:
        """A "detail" answer that sends the turn to the LLM: right if there is one."""
        return self.branch != "false" or (self.prob or 0.0) < NO_DETAIL_PROB

    @property
    def system_correct(self) -> bool | None:
        return self.llm_correct if self.deferred else self.correct


@dataclass
class Report:
    backend: str
    model: str
    min_prob: float
    n: int
    turns: int
    exit_turns_tested: int
    opt_outs_tested: int
    answered: int
    deferred_turns: int
    errors: int
    accuracy_answered: float | None
    deferral_rate: float  # share of the turns that asked for a verdict
    goodbye_deferral_rate: float  # share of the goodbye checks
    system_accuracy: float | None
    false_exits: int
    missed_opt_outs: int
    latency_p50_ms: float | None  # None offline: recordings have no timing
    latency_p95_ms: float | None
    input_tokens: int
    cost: float
    by_group: dict[str, dict[str, Any]] = field(default_factory=dict)
    gate: dict[str, Any] = field(default_factory=dict)
    items: list[ItemResult] = field(default_factory=list)

    def to_dict(self, with_items: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not with_items:
            d.pop("items")
        return d


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def _usage(client: Any) -> tuple[int, float]:
    """Input tokens and cost of the last call. Cost is the provider's own figure
    when it sends one, else tokens x the published price."""
    u = getattr(client, "last_usage", None) or {}
    raw = u.get("input_tokens", u.get("total_input_tokens", 0))
    tokens = int(raw) if isinstance(raw, (int, float)) else 0
    cost = u.get("cost")
    if isinstance(cost, (int, float)):
        return tokens, float(cost)
    price = getattr(client, "usd_per_mtok", 0.0) or 0.0
    return tokens, tokens * price / 1e6


def _group(item: Mapping[str, Any]) -> str:
    """Rare labels get a group of their own, or the many easy turns hide them."""
    label = item["label"]
    if item["slice"] in YES_NO_SLICES:
        kind = label
    elif label in (item.get("exit_ids") or []):
        kind = "leave"
    else:  # the decider's own "none" / "stay", wrapped in "__" if taken
        kind = "nothing" if label.strip("_") in ("none", "stay") else "something"
    return " ".join(filter(None, (item["slice"], str(item.get("lang", "")), kind)))


async def run_item(
    client: DecisionBackend,
    item: Mapping[str, Any],
    min_prob: float,
    skip: bool = False,
) -> ItemResult:
    """Ask one question. ``skip``: production leaves this turn to the LLM unasked."""
    label = item["label"]
    slice_ = item["slice"]
    branch: str | None = None
    prob: float | None = None
    error: str | None = None
    if hasattr(client, "last_usage"):
        client.last_usage = {}  # type: ignore[attr-defined]
    t0 = time.perf_counter()
    try:
        if skip:
            d = Decision(branch="", prob=0.0)
        elif slice_ in YES_NO_SLICES:
            d = await client.noul(item["state"], item["question"])
        else:
            opts = [Option(o["id"], o.get("description", "")) for o in item["options"]]
            d = await client.choice(
                item["state"], item["question"], opts, item.get("extract") or None
            )
        branch, prob = d.branch, d.prob
    except DecisionError as exc:
        error = str(exc)
    latency = round((time.perf_counter() - t0) * 1000, 2)
    tokens, cost = _usage(client)
    sure = prob is not None and prob >= min_prob
    if client.supports_extract and slice_ == "resolve" and not (error or sure):
        branch, sure = NO_PICK, True  # the decider drops the pick, no LLM is asked
    opt_outs = item.get("opt_out_ids") or []
    llm = item.get("llm_answer")
    exits = ["true"] if slice_ == "goodbye" else item.get("exit_ids") or []
    result = ItemResult(
        id=item["id"],
        turn=str(item.get("turn") or item["id"]),
        slice=slice_,
        lang=str(item.get("lang", "")),
        label=label,
        branch=branch,
        prob=prob,
        error=error,
        deferred=not sure,
        group=_group(item),
        skipped=skip,
        llm_correct=None if llm is None else llm == label,
        false_exit=sure and branch in exits and branch != label,
        missed_opt_out=sure and label in opt_outs and branch != label,
        tests_exit=sure and bool(exits) and label not in exits,
        tests_opt_out=sure and label in opt_outs,
        latency_ms=None if skip else latency,
        input_tokens=tokens,
        cost=cost,
    )
    if slice_ == "detail":  # the decider acts only after a clear "no detail"
        result.deferred = result.hands_over
    return result


def _summary(rs: list[ItemResult]) -> dict[str, Any]:
    answered = [r for r in rs if r.correct is not None]
    # Handing a detail over is no answer of its own; the turn's others are.
    system = [r.system_correct for r in rs if r.slice != "detail" or not r.deferred]
    return {
        "n": len(rs),
        "answered": len(answered),
        "accuracy_answered": (sum(bool(r.correct) for r in answered) / len(answered))
        if answered
        else None,
        "system_accuracy": (sum(map(bool, system)) / len(system))
        if system and None not in system
        else None,
    }


# What an offline run can show of the exit criteria in
# docs/11-typed-decision-router.md. Latency is reported, not judged.
DEFAULT_GATE: dict[str, float] = {
    "min_accuracy_answered": 0.95,  # in every group, not on average
    "max_deferral_rate": 0.20,  # of verdicts, and of goodbye checks
    "min_exit_turns": 300,  # turns that asked about leaving and should stay
}


def score(
    backend: str,
    model: str,
    min_prob: float,
    results: list[ItemResult],
    gate: Mapping[str, float] | None = None,
    *,
    timed: bool = False,
) -> Report:
    gate = {**DEFAULT_GATE, **(gate or {})}
    verdict_llm = {r.turn for r in results if r.deferred and r.slice != "goodbye"}
    for r in results:
        # One verdict per turn: an unsure answer sends its whole turn to the LLM.
        r.deferred = r.deferred or (r.slice != "goodbye" and r.turn in verdict_llm)
    turns = {r.turn for r in results}
    verdict_turns = {r.turn for r in results if r.slice != "goodbye"}
    goodbyes = [r for r in results if r.slice == "goodbye"]
    # Two rates: easy goodbye checks must not water down unsure verdicts.
    deferral_rate = len(verdict_llm) / len(verdict_turns) if verdict_turns else 0.0
    goodbye_rate = (
        sum(r.deferred for r in goodbyes) / len(goodbyes) if goodbyes else 0.0
    )
    exit_turns = len({r.turn for r in results if r.tests_exit})
    opt_outs = sum(r.tests_opt_out for r in results)
    false_exits = sum(r.false_exit for r in results)
    missed = sum(r.missed_opt_out for r in results)
    # Failed calls included: a caller waits for a timeout too.
    latencies = [r.latency_ms for r in results if timed and r.latency_ms is not None]
    # Turns that belong with the LLM prove nothing about the model either way.
    llm_turns = {
        r.turn for r in results if r.skipped or (r.slice, r.label) == ("detail", "true")
    }
    judged = [r for r in results if r.correct is not None or r.turn not in llm_turns]
    by_group = {
        k: _summary([r for r in judged if r.group == k])
        for k in sorted({r.group for r in judged})
    }
    s = _summary(results)
    # A group with no answer of the model's own is unproven, so it scores 0.
    accs = [v["accuracy_answered"] or 0.0 for v in by_group.values()]
    checks = {
        "accuracy_answered": bool(accs) and min(accs) >= gate["min_accuracy_answered"],
        "deferral_rate": max(deferral_rate, goodbye_rate) <= gate["max_deferral_rate"],
        "false_exits": false_exits == 0,
        "missed_opt_outs": missed == 0 and opt_outs > 0,
        "enough_exit_turns": exit_turns >= gate["min_exit_turns"],
    }
    return Report(
        backend=backend,
        model=model,
        min_prob=min_prob,
        n=s["n"],
        turns=len(turns),
        exit_turns_tested=exit_turns,
        opt_outs_tested=opt_outs,
        answered=s["answered"],
        deferred_turns=len(verdict_llm),
        errors=sum(1 for r in results if r.error),
        accuracy_answered=s["accuracy_answered"],
        deferral_rate=deferral_rate,
        goodbye_deferral_rate=goodbye_rate,
        system_accuracy=s["system_accuracy"],
        false_exits=false_exits,
        missed_opt_outs=missed,
        latency_p50_ms=_pct(latencies, 0.50),
        latency_p95_ms=_pct(latencies, 0.95),
        input_tokens=sum(r.input_tokens for r in results),
        cost=round(sum(r.cost for r in results), 9),
        by_group=by_group,
        gate={"thresholds": gate, "checks": checks, "passed": all(checks.values())},
        items=results,
    )


async def replay(
    client: DecisionBackend,
    items: list[Mapping[str, Any]],
    *,
    backend: str,
    min_prob: float | None = None,
    gate: Mapping[str, float] | None = None,
    timed: bool = False,
) -> Report:
    """Score ``items`` on ``client``, one request at a time.

    ``timed`` reports latency; pass it only when the answers are live.
    """
    check_items(items)
    mp = client.min_prob if min_prob is None else min_prob
    # As in the decider: a step that collects details is never sent to a client that
    # cannot extract, so none of that turn's verdict questions are.
    unasked = {
        it.get("turn") or it["id"]
        for it in items
        if it.get("extract") and not client.supports_extract
    }
    results = []
    for it in items:
        # Each item is scored on its own: an earlier failure must not trip the
        # live breaker and turn later items into "circuit open" deferrals.
        if hasattr(client, "_open_until"):
            client._open_until = 0.0  # type: ignore[attr-defined]
            client._fails = 0  # type: ignore[attr-defined]
        skip = it["slice"] != "goodbye" and (it.get("turn") or it["id"]) in unasked
        results.append(await run_item(client, it, mp, skip))
    return score(backend, client.model, mp, results, gate, timed=timed)


def format_report(r: Report) -> str:
    def f(v: float | None) -> str:
        return "n/a" if v is None else f"{v * 100:.1f}%"

    def ms(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.0f}"

    lines = [
        f"backend={r.backend} model={r.model} min_prob={r.min_prob} "
        f"questions={r.n} turns={r.turns}",
        f"  accuracy (answered) {f(r.accuracy_answered)}   "
        f"with LLM fallback {f(r.system_accuracy)}",
        f"  verdicts by the LLM {r.deferred_turns} ({f(r.deferral_rate)})   "
        f"goodbye checks by the LLM {f(r.goodbye_deferral_rate)}   "
        f"errors {r.errors}",
        f"  false exits         {r.false_exits}, {r.exit_turns_tested} staying turns   "
        f"missed opt-outs {r.missed_opt_outs} of {r.opt_outs_tested}",
        f"  latency p50/p95     {ms(r.latency_p50_ms)}/{ms(r.latency_p95_ms)} ms   "
        f"input tokens {r.input_tokens}   cost ${r.cost:.6f}",
    ]
    for k, s in r.by_group.items():
        lines.append(
            f"  [{k}] n={s['n']} answered={s['answered']} "
            f"acc={f(s['accuracy_answered'])}"
        )
    checks = " ".join(
        f"{k}={'ok' if v else 'FAIL'}" for k, v in r.gate["checks"].items()
    )
    lines.append(f"  gate: {'PASS' if r.gate['passed'] else 'FAIL'} ({checks})")
    return "\n".join(lines)
