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
from superdialog.llm.decision import Decision, DecisionClient, DecisionError, Option
from superdialog.llm.decisions_api import DecisionsApiClient
from superdialog.playbook.decider import TypedDecider, details_statement
from superdialog.playbook.director import Director
from superdialog.machine.decision_judge import DecisionCriteriaJudge
from superdialog.playbook.events import AdvanceEvent, SlotWriteEvent, UtteranceEvent
from superdialog.playbook.models import Playbook, SlotSpec
from tests.llm.test_decision import _NODE, _LLMJudge
from tests.playbook.test_director import CannedLLM, _resolve_from_state, _state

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
    assert str(req.url) == "https://api.us.typesafe.ai/v1/systemone"
    assert req.headers["authorization"] == "Bearer sk-test"
    body = json.loads(req.content)
    assert body == {
        "model": "jev-1.16.0",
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
        model="jev-1.14.0",
    )
    await client.choice("s", "q", OPTS)
    assert str(sent[0].url) == "https://us.example/v1/decisions"
    assert json.loads(sent[0].content)["model"] == "jev-1.14.0"


@pytest.mark.parametrize("backend", ["jev", "gemini"])
async def test_extraction_is_refused_without_a_request(backend: str) -> None:
    sent: list[httpx.Request] = []
    client = _api(backend, _choice("book", 0.9), sent)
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


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"confidence": 0.99},  # how peaked the answer is, not how likely
        {"probabilities": {"stay": 0.1}},
        {"probabilities": {"book": None}},
        {"probabilities": {"book": True}},
        {"probabilities": {"book": float("nan")}},
        {"probabilities": {"book": 1.2}},
        {"probabilities": [0.9]},
    ],
)
async def test_choice_without_a_usable_probability_is_an_error(
    extra: dict[str, Any],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        answer = {"type": "choice", "choice": "book", **extra}
        return httpx.Response(
            200, content=json.dumps({"answers": {"decision": answer}})
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = DecisionsApiClient("jev", "k", client=http)
    with pytest.raises(DecisionError, match="probability"):
        await client.choice("s", "q", OPTS)


@pytest.mark.parametrize(
    "answers",
    [
        {"decision": {"type": "choice", "choice": "invented"}},
        {"decision": {"type": "refusal"}},
        {"decision": {"type": "noul", "noul": 1.7}},
        {"decision": {"type": "noul"}},
        {"decision": "book"},
        {"decision": None},
        {},
    ],
)
async def test_bad_answers_raise(answers: dict[str, Any]) -> None:
    client = _api("jev", lambda b: answers)
    with pytest.raises(DecisionError):
        if "noul" in str(answers):
            await client.noul("s", "st")
        else:
            await client.choice("s", "q", OPTS)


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
        "TYPESAFE_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(decisions_api, "_SHARED", {})


def test_from_env_selects_hosted_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DECISION_ROUTER_BACKEND", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("DECISION_ROUTER_MIN_PROB", "0.7")
    monkeypatch.setenv("DECISION_ROUTER_MODE", "primary")
    client = DecisionClient.from_env()
    assert isinstance(client, DecisionsApiClient)
    assert (client.backend, client.model, client.min_prob, client.mode) == (
        "gemini",
        "gemini-decision-2",
        0.7,
        "primary",
    )
    assert DecisionClient.from_env() is client  # shared per config
    assert isinstance(TypedDecider.from_env(), TypedDecider)


@pytest.mark.parametrize(
    "env",
    [
        {"DECISION_ROUTER_BACKEND": "jev"},  # no key
        {"DECISION_ROUTER_BACKEND": "jev", "GEMINI_API_KEY": "k"},  # other key
        {
            "DECISION_ROUTER_BACKEND": "jev",
            "TYPESAFE_API_KEY": "k",
            "DECISION_ROUTER_MODE": "off",
        },
        {
            "DECISION_ROUTER_BACKEND": "jev",
            "TYPESAFE_API_KEY": "k",
            "DECISION_ROUTER_MODE": "loud",
        },
        {"DECISION_ROUTER_BACKEND": "openai", "TYPESAFE_API_KEY": "k"},
    ],
)
def test_from_env_disables_on_bad_config(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str]
) -> None:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert DecisionClient.from_env() is None


def test_backend_and_key_alone_start_in_shadow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DECISION_ROUTER_BACKEND", "jev")
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    client = DecisionClient.from_env()
    assert client is not None and client.mode == "shadow"


async def test_leftover_self_hosted_settings_are_never_used(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("DECISION_ROUTER_BACKEND", "jev")
    monkeypatch.setenv("DECISION_ROUTER_URL", "http://decision-router:8000/v1")
    monkeypatch.setenv("DECISION_ROUTER_MODEL", "self-hosted-model")
    monkeypatch.setenv("DECISION_ROUTER_API_KEY", "self-hosted-key")
    assert DecisionClient.from_env() is None  # the old key is not a hosted key
    monkeypatch.setenv("TYPESAFE_API_KEY", "hosted-key")
    with caplog.at_level("WARNING", logger="superdialog"):
        client = DecisionClient.from_env()
    assert isinstance(client, DecisionsApiClient)
    assert "DECISION_ROUTER_URL and DECISION_ROUTER_MODEL ignored" in caplog.text
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200, json={"answers": {"decision": {"type": "noul", "noul": 0.9}}}
        )

    client._fixed_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await client.noul("user: bye", "The caller said goodbye.")
    assert sent[0].url.host == "api.us.typesafe.ai"
    assert json.loads(sent[0].content)["model"] == "jev-1.16.0"
    assert sent[0].headers["authorization"] == "Bearer hosted-key"


def test_unset_backend_keeps_vllm_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DECISION_ROUTER_URL", "http://router/v1")
    monkeypatch.setenv("DECISION_ROUTER_MODEL", "ringg")
    assert type(DecisionClient.from_env()) is DecisionClient
    monkeypatch.setenv("DECISION_ROUTER_BACKEND", "vllm")
    assert type(DecisionClient.from_env()) is DecisionClient


# --- Director end to end ------------------------------------------------------


def _pb_answer(body: dict[str, Any], detail: float = 0.05) -> dict[str, Any]:
    """Sure answers for every question: no interrupt, move on to confirm."""
    q = body["questions"]["decision"]
    if q["type"] == "noul":
        p = detail if "gives, changes" in q["instructions"] else 0.95
        return {"decision": {"type": "noul", "noul": p}}
    pick = "none" if "goodbye" in q["criteria"] else "booking.confirm"
    return _choice(pick, 0.95)(body)


def _details_elsewhere(pb: Playbook) -> Playbook:
    """The same step, but another one collects the city and date."""
    here = pb.checkpoint("booking.collect")
    pb.checkpoint("booking.confirm").slots.update(here.slots)
    here.slots.clear()
    for rule in pb.checkpoint("booking.collect").advance_when:
        rule.requires = []
    return pb


@pytest.mark.parametrize("backend", ["jev", "gemini"])
async def test_director_decides_without_llm_when_no_details_are_due(
    backend: str,
) -> None:
    pb, state = _state()
    llm = CannedLLM({"advance": None})
    decider = TypedDecider(_api(backend, _pb_answer, mode="primary"))
    decision = await Director(_details_elsewhere(pb), llm, decider=decider).evaluate(
        state
    )
    adv = [e for e in decision.events if isinstance(e, AdvanceEvent)]
    assert adv and adv[0].to_checkpoint == "booking.confirm"
    assert llm.calls == []


@pytest.mark.parametrize("detail", [0.95, 0.5, 0.35])
async def test_a_detail_for_another_step_goes_to_the_llm(detail: float) -> None:
    # "No, make it Thursday" at a read-back: only the LLM can take the new value.
    pb, state = _state()
    llm = CannedLLM({"slots": {"date": "2026-06-11"}, "advance": None})
    sent: list[httpx.Request] = []
    client = _api("jev", lambda b: _pb_answer(b, detail), sent, mode="primary")
    decision = await Director(
        _details_elsewhere(pb), llm, decider=TypedDecider(client)
    ).evaluate(state)
    assert len(llm.calls) == 1
    assert [e.key for e in decision.events if isinstance(e, SlotWriteEvent)] == ["date"]
    asked = [json.loads(r.content)["questions"]["decision"] for r in sent]
    asked = [q["instructions"] for q in asked if q["type"] == "noul"]
    assert asked == [details_statement(["city", "date"])]
    # A "yes" to a value the agent proposed is a change; a "yes" to a read-back is not.
    assert "accepts from the assistant a new value" in asked[0]
    assert "city, date" in asked[0] and "already known is not a new value" in asked[0]


@pytest.mark.parametrize("replied", [False, True])
async def test_an_answer_split_in_two_goes_to_the_llm(replied: bool) -> None:
    # "Sunday would be better" / "yes that is great": the change is not in the latest
    # turn, which is all the questions are about.
    pb, state = _state()
    if replied:
        state.transcript.append(UtteranceEvent(role="assistant", text="Sunday then?"))
    state.transcript.append(UtteranceEvent(role="user", text="yes that is great"))
    llm = CannedLLM({"advance": None})
    sent: list[httpx.Request] = []
    decider = TypedDecider(_api("jev", _pb_answer, sent, mode="primary"))
    await Director(_details_elsewhere(pb), llm, decider=decider).evaluate(state)
    assert (len(llm.calls), bool(sent)) == ((0, True) if replied else (1, False))


@pytest.mark.parametrize("p,llm_calls", [(0.9, 0), (0.58, 1)])
async def test_an_unsure_look_up_pick_goes_to_the_llm(p: float, llm_calls: int) -> None:
    # Dropping it would move on with whatever the caller picked before.
    pb, state = _resolve_from_state(with_candidates=True)
    pb.checkpoint("main.collect").slots.pop("course_name")

    def answer(body: dict[str, Any]) -> dict[str, Any]:
        options = body["questions"]["decision"]["criteria"]
        if "course_ddfd8225" in options:
            return _choice("course_ddfd8225", p)(body)
        return _choice("main.done", 0.95)(body)

    llm = CannedLLM({"advance": None})
    decider = TypedDecider(_api("jev", answer, mode="primary"))
    await Director(pb, llm, decider=decider).evaluate(state)
    assert len(llm.calls) == llm_calls


async def test_a_client_that_can_extract_is_asked_as_before() -> None:
    class Old:  # written before ``supports_extract`` existed
        mode, min_prob, model = "primary", 0.6, "m"
        asked: list[Any] = []

        async def choice(
            self, state: str, question: str, options: Any, extract: Any = None
        ) -> Decision:
            self.asked.append(extract)
            pick = "none" if any(o.id == "goodbye" for o in options) else "stay"
            return Decision(pick, 0.95, {"city": "Pune"} if extract else {})

        async def noul(self, state: str, statement: str) -> Decision:
            raise AssertionError("no extra question for a client that extracts")

    pb, state = _state()
    pb.checkpoint("booking.confirm").slots["phone"] = SlotSpec()
    decider = TypedDecider(Old())  # type: ignore[arg-type]
    verdict = await decider.verdict(pb, pb.checkpoint("booking.collect"), state)
    assert verdict is not None and verdict["slots"] == {"city": "Pune"}
    llm = _LLMJudge()
    judge = DecisionCriteriaJudge(Old(), llm)  # type: ignore[arg-type]
    node = _NODE.model_copy(update={"completion_criteria": []})
    await judge.evaluate(node, [{"role": "user", "content": "Pune"}], {})
    assert Old.asked[-1] and llm.calls == 0


@pytest.mark.parametrize("backend", ["jev", "gemini"])
@pytest.mark.parametrize("mode", ["primary", "shadow"])
async def test_director_leaves_steps_that_collect_details_to_the_llm(
    backend: str, mode: str
) -> None:
    pb, state = _state()
    llm = CannedLLM({"slots": {"city": "Pune"}, "advance": None})
    sent: list[httpx.Request] = []
    decider = TypedDecider(_api(backend, _pb_answer, sent, mode=mode))
    decision = await Director(pb, llm, decider=decider).evaluate(state)
    assert len(llm.calls) == 1
    assert sent == []  # nothing asked, so no delay and no transcript shared
    slots = {e.key: e.value for e in decision.events if isinstance(e, SlotWriteEvent)}
    assert slots == {"city": "Pune"}


async def test_flow_judge_leaves_nodes_that_collect_details_to_the_llm() -> None:
    llm = _LLMJudge()
    sent: list[httpx.Request] = []
    client = _api("jev", _choice("city_given", 0.95), sent, mode="primary")
    judge = DecisionCriteriaJudge(client, llm)  # type: ignore[arg-type]
    result = await judge.evaluate(_NODE, [{"role": "user", "content": "Pune"}], {})
    assert result.recommended_edge_id == "to_llm_pick" and llm.calls == 1
    assert sent == []


async def test_director_goodbye_confirmed_by_gemini() -> None:
    # A step that collects details goes to the LLM, whose verdict proposes the
    # goodbye; Gemini's noul then confirms it instead of the
    # LLM goodbye classifier (one LLM call, not two).
    pb, state = _state([UtteranceEvent(role="user", text="okay bye")])
    sent: list[httpx.Request] = []
    llm = CannedLLM({"interrupt": "goodbye"})
    client = _api(
        "gemini",
        lambda b: {"decision": {"type": "noul", "noul": 0.97}},
        sent,
        mode="primary",
    )
    decision = await Director(pb, llm, decider=TypedDecider(client)).evaluate(state)
    adv = [e for e in decision.events if isinstance(e, AdvanceEvent)]
    assert adv and adv[0].to_checkpoint == "booking.close"
    assert len(llm.calls) == 1
    assert [json.loads(r.content)["questions"]["decision"]["type"] for r in sent] == [
        "noul"
    ]
