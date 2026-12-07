"""The text transport: turn logging, agent events, infra errors, Bearer auth."""

from pathlib import Path

import httpx
import pytest

from superdialog.eval.endpoints.openai_client import OpenAICompatEndpoint
from superdialog.voiceenv.events import EpisodeLog
from superdialog.voiceenv.transports import InfraError
from superdialog.voiceenv.transports.text import TextTransport
from tests.voiceenv.fakes import FakeEndpoint


def _log(tmp_path: Path) -> EpisodeLog:
    return EpisodeLog("ep", tmp_path / "events.jsonl")


async def test_turns_are_logged_in_order_with_agent_events(tmp_path: Path) -> None:
    endpoint = FakeEndpoint(
        events=[
            ("agent", "tool_call", {"tool": "book", "args": {"day": "fri"}}),
            ("tool", "tool_result", {"tool": "book", "ok": True}),
        ]
    )
    log = _log(tmp_path)
    transport = TextTransport(endpoint, log)
    assert await transport.start() == "Hello, clinic here."
    assert await transport.send("book friday") == "echo: book friday"
    kinds = [(e.actor, e.kind) for e in log.events]
    assert kinds == [
        ("transport", "connected"),
        ("agent", "tool_call"),  # drained after start(): events queued up front
        ("tool", "tool_result"),
        ("agent", "utterance"),
        ("user", "utterance"),
        ("agent", "utterance"),
    ]
    assert [e.seq for e in log.events] == list(range(1, 7))
    assert log.events[-1].payload["latency_ms"] >= 0


async def test_events_land_between_user_turn_and_reply(tmp_path: Path) -> None:
    endpoint = FakeEndpoint()
    log = _log(tmp_path)
    transport = TextTransport(endpoint, log)
    await transport.start()
    endpoint._events = [("agent", "advance", {"to": "confirm"})]
    await transport.send("yes")
    assert [e.kind for e in log.events[-3:]] == ["utterance", "advance", "utterance"]
    assert log.events[-3].actor == "user"


async def test_endpoint_without_drain_events(tmp_path: Path) -> None:
    class Plain:
        async def start(self) -> str:
            return "hi"

        async def turn(self, text: str) -> str:
            return ""

        def reset(self) -> None: ...

    log = _log(tmp_path)
    transport = TextTransport(Plain(), log)
    await transport.start()
    assert await transport.send("x") == ""
    assert not transport.ended
    assert log.events[-1].payload["text"] == ""


async def test_ended_follows_endpoint(tmp_path: Path) -> None:
    transport = TextTransport(FakeEndpoint(end_after=1), _log(tmp_path))
    assert not transport.ended
    await transport.send("bye")
    assert transport.ended


def _openai(handler, api_key: str | None = None) -> OpenAICompatEndpoint:  # type: ignore[no-untyped-def]
    client = httpx.AsyncClient(
        base_url="http://supervoice", transport=httpx.MockTransport(handler)
    )
    return OpenAICompatEndpoint(
        "http://supervoice",
        model="agent",
        session_id="s",
        client=client,
        api_key=api_key,
    )


def _reply(text: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


async def test_supervoice_endpoint_sends_bearer_and_completes(tmp_path: Path) -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        if request.headers.get("authorization") != "Bearer tok":
            return httpx.Response(401)
        return _reply("hello")

    transport = TextTransport(_openai(handler, api_key="tok"), _log(tmp_path))
    assert await transport.start() == "hello"
    assert await transport.send("hi") == "hello"
    assert seen == ["Bearer tok", "Bearer tok"]


@pytest.mark.parametrize("status", [401, 403, 502, 503])
async def test_auth_and_gateway_statuses_are_infra_errors(
    tmp_path: Path, status: int
) -> None:
    transport = TextTransport(_openai(lambda r: httpx.Response(status)), _log(tmp_path))
    with pytest.raises(InfraError):
        await transport.start()


async def test_connection_refused_is_infra_error(tmp_path: Path) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(InfraError, match="unreachable"):
        await TextTransport(_openai(refuse), _log(tmp_path)).start()


async def test_agent_500_is_not_an_infra_error(tmp_path: Path) -> None:
    transport = TextTransport(_openai(lambda r: httpx.Response(500)), _log(tmp_path))
    with pytest.raises(httpx.HTTPStatusError):
        await transport.start()
