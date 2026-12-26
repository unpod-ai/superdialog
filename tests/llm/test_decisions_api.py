"""Hosted decision models (Jev, Gemini Decision): client, env wiring, Director.

A fake Decisions API (httpx.MockTransport) answers each request through an
``answer(body) -> answers`` callback. No test makes a network call.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from superdialog.llm import decisions_api
from superdialog.llm.decision import DecisionClient, DecisionError, Option
from superdialog.llm.decisions_api import DecisionsApiClient
from superdialog.playbook.decider import TypedDecider
from superdialog.playbook.director import Director
from superdialog.playbook.events import AdvanceEvent, SlotWriteEvent, UtteranceEvent
from tests.playbook.test_director import CannedLLM, _state

Answer = Callable[[dict[str, Any]], dict[str, Any]]
OPTS = [Option("book", "caller wants to book"), Option("stay", "anything else")]


def _api(
    backend: str, answer: Answer, sent: list[httpx.Request] | None = None, **kw: Any
) -> DecisionsApiClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if sent is not None:
            sent.append(request)
        return httpx.Response(
            200,
            json={
                "answers": answer(json.loads(request.content)),
                "usage": {"input_tokens": 50},
            },
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return DecisionsApiClient(backend, "sk-test", client=http, **kw)  # type: ignore[arg-type]


def _choice(branch: str, prob: float) -> Answer:
    return lambda body: {
        "decision": {
            "type": "choice",
            "choice": branch,
            "confidence": prob,
            "probabilities": {branch: prob},
        }
    }


# --- wire format --------------------------------------------------------------


async def test_jev_request_shape_and_answer() -> None:
    sent: list[httpx.Request] = []
    client = _api("jev", _choice("book", 0.91), sent)
    d = await client.choice("user: book me in", "Which option?", OPTS)
    assert (d.branch, d.prob, d.extracted) == ("book", 0.91, {})
    req = sent[0]
    assert str(req.url) == "https://openrouter.ai/api/v1/decisions"
    assert req.headers["authorization"] == "Bearer sk-test"
    body = json.loads(req.content)
    assert body == {
        "model": "typesafe/jev-1.14",
        "state": "user: book me in",
        "questions": {
            "decision": {
                "type": "choice",
                "instructions": "Which option?",
                "criteria": {"book": "caller wants to book", "stay": "anything else"},
            }
        },
    }


async def test_gemini_request_shape() -> None:
    sent: list[httpx.Request] = []
    client = _api("gemini", lambda b: {"decision": {"type": "noul", "noul": 0.2}}, sent)
    d = await client.noul("user: no thanks", "The caller said goodbye.")
    assert (d.branch, d.prob) == ("false", pytest.approx(0.8))
    req = sent[0]
    assert str(req.url) == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert req.headers["x-goog-api-key"] == "sk-test"
    assert "authorization" not in req.headers
    body = json.loads(req.content)
    assert body["model"] == "gemini-decision-2"
    assert body["input"] == "user: no thanks" and "state" not in body
    assert body["questions"] == {
        "decision": {"type": "noul", "instructions": "The caller said goodbye."}
    }


async def test_url_and_model_overrides() -> None:
    sent: list[httpx.Request] = []
    client = _api(
        "jev",
        _choice("book", 0.9),
        sent,
        url="https://us.example/v1/decisions",
        model="typesafe/jev-1.13",
    )
    await client.choice("s", "q", OPTS)
    assert str(sent[0].url) == "https://us.example/v1/decisions"
    assert json.loads(sent[0].content)["model"] == "typesafe/jev-1.13"


async def test_jev_extraction_uses_native_spans() -> None:
    sent: list[httpx.Request] = []

    def answer(body: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "decision": {
                "type": "choice",
                "choice": "book",
                "probabilities": {"book": 0.9},
            }
        }
        for k, q in body["questions"].items():
            if k != "decision":
                out[k] = {
                    "type": q["type"],
                    "value": {"date": "2026-12-29", "guests": 4}[q["instructions"]],
                    "span": "next tuesday"
                    if q["instructions"] == "date"
                    else "four of us",
                }
        return out

    client = _api("jev", answer, sent)
    extract = {
        "date": {"type": "string", "description": "date"},
        "date__span": {"type": "string", "description": "words for date"},
        "guests": {"type": "integer", "description": "guests"},
    }
    d = await client.choice("user: next tuesday, four of us", "q", OPTS, extract)
    assert d.extracted == {
        "date": "2026-12-29",
        "date__span": "next tuesday",
        "guests": 4,
    }
    qs = json.loads(sent[0].content)["questions"]
    # __span costs no question: Jev returns the span on the base field.
    assert sorted(q["type"] for k, q in qs.items() if k != "decision") == [
        "extract_number",
        "extract_text",
    ]
    assert any(q.get("integer") for q in qs.values())


async def test_gemini_extraction_defers_without_a_request() -> None:
    sent: list[httpx.Request] = []
    client = _api("gemini", _choice("book", 0.9), sent)
    assert client.supports_extract is False
    for _ in range(4):
        with pytest.raises(DecisionError, match="cannot extract"):
            await client.choice(
                "s", "q", OPTS, {"x": {"type": "string", "description": "x"}}
            )
    assert sent == []
    # Not a backend failure: the breaker stays shut for the next real call.
    assert (await client.choice("s", "q", OPTS)).branch == "book"


@pytest.mark.parametrize(
    "p,branch,prob", [(0.97, "true", 0.97), (0.5, "true", 0.5), (0.1, "false", 0.9)]
)
async def test_noul_maps_probability(p: float, branch: str, prob: float) -> None:
    d = await _api("jev", lambda b: {"decision": {"type": "noul", "noul": p}}).noul(
        "s", "st"
    )
    assert (d.branch, d.prob) == (branch, pytest.approx(prob))


async def test_choice_prob_falls_back_to_confidence_then_one() -> None:
    d = await _api(
        "jev",
        lambda b: {"decision": {"type": "choice", "choice": "book", "confidence": 0.7}},
    ).choice("s", "q", OPTS)
    assert d.prob == 0.7
    d = await _api(
        "jev", lambda b: {"decision": {"type": "choice", "choice": "book"}}
    ).choice("s", "q", OPTS)
    assert d.prob == 1.0


@pytest.mark.parametrize(
    "answers",
    [
        {"decision": {"type": "choice", "choice": "invented"}},
        {"decision": {"type": "refusal"}},
        {"decision": {"type": "noul", "noul": 1.7}},
        {},
    ],
)
async def test_bad_answers_raise(answers: dict[str, Any]) -> None:
    client = _api("jev", lambda b: answers)
    with pytest.raises(DecisionError):
        if answers.get("decision", {}).get("type") == "noul":
            await client.noul("s", "st")
        else:
            await client.choice("s", "q", OPTS)


async def test_missing_field_answer_raises() -> None:
    client = _api("jev", _choice("book", 0.9))
    with pytest.raises(DecisionError, match="no answer for field"):
        await client.choice(
            "s", "q", OPTS, {"x": {"type": "string", "description": "x"}}
        )


async def test_http_error_hides_body_and_opens_breaker() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            429, json={"error": {"code": 429, "message": "echo: user: my card is 4111"}}
        )

    client = DecisionsApiClient(
        "jev", "k", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    for _ in range(5):
        with pytest.raises(DecisionError) as info:
            await client.noul("s", "st")
        assert "4111" not in str(info.value)
    assert calls == 3


async def test_timeout_raises_decision_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, json={"answers": {}})

    client = DecisionsApiClient(
        "gemini",
        "k",
        timeout=0.05,
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(DecisionError, match="timed out"):
        await client.noul("s", "st")


async def test_state_is_tail_clipped() -> None:
    sent: list[httpx.Request] = []
    client = _api("jev", _choice("book", 0.9), sent, max_state_chars=10)
    await client.choice("x" * 50 + "user: yes", "q", OPTS)
    assert json.loads(sent[0].content)["state"] == "user: yes"[-10:].rjust(10, "x")


# --- env wiring -------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in (
        "DECISION_ROUTER_BACKEND",
        "DECISION_ROUTER_URL",
        "DECISION_ROUTER_MODEL",
        "DECISION_ROUTER_API_KEY",
        "DECISION_ROUTER_MODE",
        "DECISION_ROUTER_TIMEOUT",
        "DECISION_ROUTER_MIN_PROB",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(decisions_api, "_SHARED", {})


def test_from_env_selects_hosted_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DECISION_ROUTER_BACKEND", "gemini")
    monkeypatch.setenv("DECISION_ROUTER_API_KEY", "k")
    monkeypatch.setenv("DECISION_ROUTER_MIN_PROB", "0.7")
    monkeypatch.setenv("DECISION_ROUTER_MODE", "shadow")
    client = DecisionClient.from_env()
    assert isinstance(client, DecisionsApiClient)
    assert (client.backend, client.model, client.min_prob, client.mode) == (
        "gemini",
        "gemini-decision-2",
        0.7,
        "shadow",
    )
    assert DecisionClient.from_env() is client  # shared per config
    assert isinstance(TypedDecider.from_env(), TypedDecider)


@pytest.mark.parametrize(
    "env",
    [
        {"DECISION_ROUTER_BACKEND": "jev"},  # no key
        {
            "DECISION_ROUTER_BACKEND": "jev",
            "DECISION_ROUTER_API_KEY": "k",
            "DECISION_ROUTER_MODE": "off",
        },
        {
            "DECISION_ROUTER_BACKEND": "jev",
            "DECISION_ROUTER_API_KEY": "k",
            "DECISION_ROUTER_MODE": "loud",
        },
        {"DECISION_ROUTER_BACKEND": "openai", "DECISION_ROUTER_API_KEY": "k"},
    ],
)
def test_from_env_disables_on_bad_config(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str]
) -> None:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert DecisionClient.from_env() is None


def test_unset_backend_keeps_vllm_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DECISION_ROUTER_URL", "http://router/v1")
    monkeypatch.setenv("DECISION_ROUTER_MODEL", "ringg")
    assert type(DecisionClient.from_env()) is DecisionClient
    monkeypatch.setenv("DECISION_ROUTER_BACKEND", "vllm")
    assert type(DecisionClient.from_env()) is DecisionClient


# --- Director end to end ------------------------------------------------------


def _pb_answer(advance_prob: float = 0.9) -> Answer:
    def answer(body: dict[str, Any]) -> dict[str, Any]:
        q = body["questions"]
        crit = q["decision"].get("criteria", {})
        if q["decision"]["type"] == "noul":
            return {"decision": {"type": "noul", "noul": 0.95}}
        if "goodbye" in crit:  # interrupt question
            return {
                "decision": {
                    "type": "choice",
                    "choice": "none",
                    "probabilities": {"none": 0.95},
                }
            }
        out: dict[str, Any] = {
            "decision": {
                "type": "choice",
                "choice": "booking.confirm",
                "probabilities": {"booking.confirm": advance_prob},
            }
        }
        values = {"city": ("Pune", "Pune"), "date": ("2026-06-11", "tomorrow")}
        for k, spec in q.items():
            if k != "decision":
                name = (
                    "date" if "yyyy-mm-dd" in spec["instructions"].lower() else "city"
                )
                out[k] = {
                    "type": spec["type"],
                    "value": values[name][0],
                    "span": values[name][1],
                }
        return out

    return answer


async def test_director_runs_on_jev_and_skips_llm() -> None:
    pb, state = _state()
    llm = CannedLLM({"advance": None})
    decision = await Director(
        pb, llm, decider=TypedDecider(_api("jev", _pb_answer()))
    ).evaluate(state)
    slots = {e.key: e.value for e in decision.events if isinstance(e, SlotWriteEvent)}
    assert slots["city"] == "Pune"
    adv = [e for e in decision.events if isinstance(e, AdvanceEvent)]
    assert adv and adv[0].to_checkpoint == "booking.confirm"
    assert llm.calls == []


async def test_director_on_gemini_extraction_checkpoint_falls_back_to_llm() -> None:
    pb, state = _state()
    llm = CannedLLM({"slots": {"city": "Pune"}, "advance": None})
    decision = await Director(
        pb, llm, decider=TypedDecider(_api("gemini", _pb_answer()))
    ).evaluate(state)
    assert len(llm.calls) == 1  # Gemini cannot extract the checkpoint's slots
    assert not [e for e in decision.events if isinstance(e, AdvanceEvent)]


async def test_director_goodbye_confirmed_by_gemini() -> None:
    # Gemini cannot extract, so on a slot-filling checkpoint the LLM verdict
    # proposes the goodbye; Gemini's noul then confirms it instead of the
    # LLM goodbye classifier (one LLM call, not two).
    pb, state = _state([UtteranceEvent(role="user", text="okay bye")])
    sent: list[httpx.Request] = []
    llm = CannedLLM({"interrupt": "goodbye"})
    client = _api(
        "gemini", lambda b: {"decision": {"type": "noul", "noul": 0.97}}, sent
    )
    decision = await Director(pb, llm, decider=TypedDecider(client)).evaluate(state)
    adv = [e for e in decision.events if isinstance(e, AdvanceEvent)]
    assert adv and adv[0].to_checkpoint == "booking.close"
    assert len(llm.calls) == 1
    assert any(
        json.loads(r.content)["questions"]["decision"]["type"] == "noul" for r in sent
    )
