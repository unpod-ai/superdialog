"""OpenAICompatEndpoint sends a Bearer token only when one is configured."""

import httpx

from superdialog.eval.endpoints.openai_client import OpenAICompatEndpoint


def _client(seen: list[httpx.Request]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = {"choices": [{"message": {"content": "hi"}}]}
        return httpx.Response(200, json=body)

    return httpx.AsyncClient(
        base_url="http://sv.test", transport=httpx.MockTransport(handler)
    )


async def test_bearer_token_sent_when_configured() -> None:
    seen: list[httpx.Request] = []
    ep = OpenAICompatEndpoint(
        "http://sv.test", "pb_1", "s1", client=_client(seen), api_key="sk-test"
    )
    assert await ep.turn("hello") == "hi"
    assert seen[0].headers["Authorization"] == "Bearer sk-test"


async def test_no_authorization_header_without_key() -> None:
    seen: list[httpx.Request] = []
    ep = OpenAICompatEndpoint("http://sv.test", "pb_1", "s1", client=_client(seen))
    await ep.start()
    assert "Authorization" not in seen[0].headers


async def test_empty_key_treated_as_absent() -> None:
    seen: list[httpx.Request] = []
    ep = OpenAICompatEndpoint(
        "http://sv.test", "pb_1", "s1", client=_client(seen), api_key=""
    )
    await ep.start()
    assert "Authorization" not in seen[0].headers
