"""LitellmProvider.complete() reads one response, whatever options it gets.

stream() retries an empty stream with complete(**opts). The prompt brain's
options carried ``stream=True``, litellm then returned a CustomStreamWrapper,
and complete() raised on ``.choices``: the closing round crashed on vLLM Gemma.
"""

from types import SimpleNamespace
from typing import Any

import pytest

import superdialog.llm.litellm_provider as lp


def _response(text: str) -> SimpleNamespace:
    msg = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)


@pytest.mark.anyio
async def test_complete_drops_a_callers_stream_flag(monkeypatch) -> None:
    seen: list[dict[str, Any]] = []

    async def acompletion(**kw: Any) -> SimpleNamespace:
        seen.append(kw)
        return _response("hello")

    monkeypatch.setattr(lp.litellm, "acompletion", acompletion)
    provider = lp.LitellmProvider("openai/gpt-4.1-mini", temperature=0)

    result = await provider.complete(
        [{"role": "user", "content": "hi"}],
        stream=True,
        stream_options={"include_usage": True},
        tool_choice="none",
    )

    assert result.text == "hello"
    assert "stream" not in seen[0] and "stream_options" not in seen[0]
    assert seen[0]["tool_choice"] == "none" and seen[0]["temperature"] == 0


@pytest.mark.anyio
async def test_the_empty_stream_retry_reads_a_plain_response(monkeypatch) -> None:
    """End to end: a stream with usage but no content, then the retry."""

    class _Stream:
        def __aiter__(self):
            async def gen():
                yield SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )

            return gen()

    calls: list[dict[str, Any]] = []

    async def acompletion(**kw: Any) -> Any:
        calls.append(kw)
        return _Stream() if kw.get("stream") else _response("Booked.")

    monkeypatch.setattr(lp.litellm, "acompletion", acompletion)
    provider = lp.LitellmProvider("openai/gemma")

    text = "".join(
        [
            c.text or ""
            async for c in provider.stream(
                [{"role": "user", "content": "x"}], stream=True
            )
        ]
    )

    assert text == "Booked."
    assert [bool(c.get("stream")) for c in calls] == [True, False]
