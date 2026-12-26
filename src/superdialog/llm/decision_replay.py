"""Offline replay test for decision models.

Runs a labelled set of decisions through one backend (Jev, Gemini or the
self-hosted vLLM router) and scores it the way production uses it: an answer
under ``min_prob`` or a failed request is *deferred* to the LLM verdict.

Labelled set: JSONL, one decision per line::

    {"id": "w-001", "slice": "interrupt", "lang": "en",
     "kind": "choice",                       # or "noul"
     "state": "user: ...\\nassistant: ...",   # masked transcript only
     "question": "...",                      # same text the decider sends
     "options": [{"id": "none", "description": "..."}, ...],   # choice only
     "extract": {"date": {"type": "string", "description": "..."}},  # optional
     "label": "none",                        # option id, or "true"/"false"
     "label_extracted": {"date": "2026-12-30"},                 # optional
     "llm_answer": "none",                   # optional: today's LLM verdict
     "goodbye_ids": ["goodbye"]}             # optional: options that end the call

A *false goodbye* is an answered item that ends the call when it should not:
a ``goodbye``-slice ``noul`` answered true against a false label, or a choice
landing on one of ``goodbye_ids`` against a different label.

Recordings: JSONL of ``{"key", "status", "body"}``. ``key`` is the SHA-256 of
the backend name plus the canonical request body, so a recording only answers
the exact request it was made for -- change a question's wording and the
replay fails loudly instead of scoring stale answers. A request with no
recording is an error, never a network call.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .decision import DecisionBackend, DecisionError, Option

GOODBYE_SLICE = "goodbye"


def request_key(backend: str, body: Mapping[str, Any]) -> str:
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(f"{backend}\n{canon}".encode()).hexdigest()


class MissingRecording(LookupError):
    pass


def recorded_transport(
    backend: str, recordings: Iterable[Mapping[str, Any]]
) -> httpx.MockTransport:
    """httpx transport that answers only from recordings. Never touches the network."""
    table = {r["key"]: r for r in recordings}

    def handler(request: httpx.Request) -> httpx.Response:
        key = request_key(backend, json.loads(request.content))
        rec = table.get(key)
        if rec is None:
            raise MissingRecording(f"no recording for request {key[:12]}")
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
        resp = await self.inner.handle_async_request(request)
        raw = await resp.aread()
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            body = {}
        self.recordings.append(
            {
                "key": request_key(self.backend, json.loads(request.content)),
                "status": resp.status_code,
                "body": body,
            }
        )
        return httpx.Response(resp.status_code, json=body)

    async def aclose(self) -> None:
        await self.inner.aclose()


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: {exc}") from None
    return out


@dataclass
class ItemResult:
    id: str
    slice: str
    lang: str
    label: str
    branch: str | None
    prob: float | None
    error: str | None
    deferred: bool
    correct: bool | None  # None when deferred
    system_correct: bool | None  # with LLM fallback; None when unknown
    false_goodbye: bool = False
    fields_total: int = 0
    fields_correct: int = 0
    latency_ms: float = 0.0
    input_tokens: int = 0
    cost: float = 0.0


@dataclass
class Report:
    backend: str
    model: str
    min_prob: float
    n: int
    answered: int
    deferred: int
    errors: int
    accuracy_answered: float | None
    deferral_rate: float
    system_accuracy: float | None
    false_goodbyes: int
    field_accuracy: float | None
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    input_tokens: int
    cost: float
    by_slice: dict[str, dict[str, Any]] = field(default_factory=dict)
    gate: dict[str, Any] = field(default_factory=dict)
    items: list[ItemResult] = field(default_factory=list)

    def to_dict(self, with_items: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not with_items:
            d.pop("items")
        return d


def _norm(v: Any) -> str:
    return str(v).strip().lower() if v is not None else ""


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def _usage(client: Any) -> tuple[int, float]:
    """Input tokens and cost of the last call. Cost is the provider's own figure
    when it sends one (Jev via OpenRouter), else tokens x the published price."""
    u = getattr(client, "last_usage", None) or {}
    raw = u.get("input_tokens", u.get("total_input_tokens", 0))
    tokens = int(raw) if isinstance(raw, (int, float)) else 0
    cost = u.get("cost")
    if isinstance(cost, (int, float)):
        return tokens, float(cost)
    price = getattr(client, "usd_per_mtok", 0.0) or 0.0
    return tokens, tokens * price / 1e6


async def run_item(
    client: DecisionBackend, item: Mapping[str, Any], min_prob: float
) -> ItemResult:
    label = str(item["label"])
    branch: str | None = None
    prob: float | None = None
    error: str | None = None
    extracted: dict[str, Any] = {}
    if hasattr(client, "last_usage"):
        client.last_usage = {}  # type: ignore[attr-defined]
    t0 = time.perf_counter()
    try:
        if item["kind"] == "noul":
            d = await client.noul(item["state"], item["question"])
        else:
            opts = [Option(o["id"], o.get("description", "")) for o in item["options"]]
            d = await client.choice(
                item["state"], item["question"], opts, item.get("extract") or None
            )
        branch, prob, extracted = d.branch, d.prob, d.extracted
    except (DecisionError, MissingRecording) as exc:
        error = str(exc)
    latency = (time.perf_counter() - t0) * 1000
    tokens, cost = _usage(client)
    deferred = error is not None or (prob is not None and prob < min_prob)
    correct = None if deferred else branch == label
    llm = item.get("llm_answer")
    if not deferred:
        system_correct: bool | None = correct
    elif llm is not None:
        system_correct = str(llm) == label
    else:
        system_correct = None
    false_goodbye = not deferred and (
        (
            item.get("slice") == GOODBYE_SLICE
            and item["kind"] == "noul"
            and label == "false"
            and branch == "true"
        )
        or (branch in (item.get("goodbye_ids") or []) and branch != label)
    )
    want = item.get("label_extracted") or {}
    f_ok = (
        sum(1 for k, v in want.items() if _norm(extracted.get(k)) == _norm(v))
        if not deferred
        else 0
    )
    return ItemResult(
        id=str(item.get("id", "")),
        slice=str(item.get("slice", "")),
        lang=str(item.get("lang", "")),
        label=label,
        branch=branch,
        prob=prob,
        error=error,
        deferred=deferred,
        correct=correct,
        system_correct=system_correct,
        false_goodbye=false_goodbye,
        fields_total=len(want) if not deferred else 0,
        fields_correct=f_ok,
        latency_ms=round(latency, 2),
        input_tokens=tokens,
        cost=cost,
    )


def _summary(rs: list[ItemResult]) -> dict[str, Any]:
    answered = [r for r in rs if not r.deferred]
    known = [r for r in rs if r.system_correct is not None]
    return {
        "n": len(rs),
        "answered": len(answered),
        "accuracy_answered": (sum(bool(r.correct) for r in answered) / len(answered))
        if answered
        else None,
        "deferral_rate": (1 - len(answered) / len(rs)) if rs else 0.0,
        "system_accuracy": (sum(bool(r.system_correct) for r in known) / len(known))
        if known and len(known) == len(rs)
        else None,
    }


# Exit criteria from docs/11-typed-decision-router.md ("Exit criteria for primary").
DEFAULT_GATE = {
    "min_accuracy_answered": 0.95,  # advance / interrupt agreement
    "max_false_goodbyes": 0,
    "max_deferral_rate": 0.20,
}


def score(
    backend: str,
    model: str,
    min_prob: float,
    results: list[ItemResult],
    gate: Mapping[str, float] | None = None,
) -> Report:
    gate = {**DEFAULT_GATE, **(gate or {})}
    s = _summary(results)
    latencies = [r.latency_ms for r in results if r.error is None]
    fields_total = sum(r.fields_total for r in results)
    false_gb = sum(1 for r in results if r.false_goodbye)
    slices: dict[str, list[ItemResult]] = {}
    for r in results:
        slices.setdefault(r.slice or "-", []).append(r)
    acc = s["accuracy_answered"]
    checks = {
        "accuracy_answered": acc is not None and acc >= gate["min_accuracy_answered"],
        "false_goodbyes": false_gb <= gate["max_false_goodbyes"],
        "deferral_rate": s["deferral_rate"] <= gate["max_deferral_rate"],
    }
    return Report(
        backend=backend,
        model=model,
        min_prob=min_prob,
        n=s["n"],
        answered=s["answered"],
        deferred=s["n"] - s["answered"],
        errors=sum(1 for r in results if r.error),
        accuracy_answered=acc,
        deferral_rate=s["deferral_rate"],
        system_accuracy=s["system_accuracy"],
        false_goodbyes=false_gb,
        field_accuracy=(sum(r.fields_correct for r in results) / fields_total)
        if fields_total
        else None,
        latency_p50_ms=_pct(latencies, 0.50),
        latency_p95_ms=_pct(latencies, 0.95),
        input_tokens=sum(r.input_tokens for r in results),
        cost=round(sum(r.cost for r in results), 9),
        by_slice={k: _summary(v) for k, v in sorted(slices.items())},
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
) -> Report:
    """Score ``items`` on ``client``, one request at a time (latency stays per call)."""
    mp = client.min_prob if min_prob is None else min_prob
    results = []
    for it in items:
        # Each item is scored on its own: an earlier failure must not trip the
        # live breaker and turn later items into "circuit open" deferrals.
        if hasattr(client, "_open_until"):
            client._open_until = 0.0  # type: ignore[attr-defined]
            client._fails = 0  # type: ignore[attr-defined]
        results.append(await run_item(client, it, mp))
    return score(backend, client.model, mp, results, gate)


def format_report(r: Report) -> str:
    def f(v: float | None, pct: bool = True) -> str:
        if v is None:
            return "n/a"
        return f"{v * 100:.1f}%" if pct else f"{v:.0f}"

    lines = [
        f"backend={r.backend} model={r.model} min_prob={r.min_prob} n={r.n}",
        (
            f"  accuracy (answered) {f(r.accuracy_answered)}   "
            f"deferred {r.deferred} ({f(r.deferral_rate)}), errors {r.errors}"
        ),
        (
            f"  with LLM fallback   {f(r.system_accuracy)}   "
            f"false goodbyes {r.false_goodbyes}   field accuracy {f(r.field_accuracy)}"
        ),
        (
            f"  latency p50/p95     {f(r.latency_p50_ms, False)}/{f(r.latency_p95_ms, False)} ms   "
            f"input tokens {r.input_tokens}   cost {r.cost}"
        ),
    ]
    for k, s in r.by_slice.items():
        lines.append(
            f"  [{k}] n={s['n']} acc={f(s['accuracy_answered'])} deferral={f(s['deferral_rate'])}"
        )
    checks = " ".join(
        f"{k}={'ok' if v else 'FAIL'}" for k, v in r.gate["checks"].items()
    )
    lines.append(f"  gate: {'PASS' if r.gate['passed'] else 'FAIL'} ({checks})")
    return "\n".join(lines)
