"""Judges: provider separation, JSON parsing, the EVA-style trace."""

import json
from pathlib import Path

import pytest

from superdialog.voiceenv.judges import (
    ConfigError,
    Judge,
    check_judge_provider,
    judge_trace,
    parse_json,
    provider_of,
)
from tests.voiceenv.fakes import FakeLLM, events, said


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("openai/gpt-4.1-mini", "openai"),
        ("Anthropic/claude-sonnet-5", "anthropic"),
        ("gpt-4.1", "openai"),
        ("o3-mini", "openai"),
        ("claude-3-haiku", "anthropic"),
        ("gemini-2.0-flash", "gemini"),
        ("mystery", "mystery"),
    ],
)
def test_provider_of(model: str, provider: str) -> None:
    assert provider_of(model) == provider


def test_same_provider_judge_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="same provider"):
        check_judge_provider("openai/gpt-5", ["gpt-4.1-mini"])


def test_director_model_counts_as_the_agent() -> None:
    with pytest.raises(ConfigError):
        check_judge_provider(
            "anthropic/claude", ["openai/gpt-4.1", "anthropic/claude-haiku"]
        )


def test_override_and_distinct_providers_pass() -> None:
    check_judge_provider("openai/gpt-5", ["openai/gpt-4.1"], allow_same=True)
    check_judge_provider("anthropic/claude-sonnet-5", ["openai/gpt-4.1"])
    check_judge_provider("anthropic/claude", [])


@pytest.mark.parametrize(
    "text",
    [
        '{"rating": 3}',
        '```json\n{"rating": 3}\n```',
        'Here you go: {"rating": 3} hope that helps',
    ],
)
def test_parse_json_tolerates_fences_and_prose(text: str) -> None:
    assert parse_json(text) == {"rating": 3}


def test_parse_json_arrays_and_garbage() -> None:
    assert parse_json('[{"turn_id": 1, "rating": 2}]')[0]["rating"] == 2
    with pytest.raises(json.JSONDecodeError):
        parse_json("no json here")


async def test_judge_asks_once_and_parses() -> None:
    llm = FakeLLM(said('{"rating": 2}'))
    assert await Judge(llm, opts={"temperature": 0}).ask("rate it") == {"rating": 2}
    assert llm.calls[0]["messages"] == [{"role": "user", "content": "rate it"}]
    assert llm.calls[0]["opts"] == {"temperature": 0}


def test_judge_trace_groups_by_turn(tmp_path: Path) -> None:
    trace = judge_trace(
        events(
            tmp_path,
            ("transport", "connected", {}),
            ("agent", "utterance", {"text": "Hello"}),
            ("user", "utterance", {"text": "Book friday"}),
            ("agent", "tool_call", {"tool": "book", "args": {"day": "fri"}}),
            ("tool", "tool_result", {"tool": "book", "ok": True, "data": {"id": 1}}),
            ("tool", "tool_result", {"tool": "book", "ok": False, "error": "full"}),
            ("agent", "utterance", {"text": "Done"}),
        )
    )
    assert trace == (
        "Turn 0:\n  assistant: Hello\n\n"
        "Turn 1:\n  user: Book friday\n"
        "  tool_call: book({'day': 'fri'})\n"
        "  tool_response: book: {'id': 1}\n"
        "  tool_response: book: full\n"
        "  assistant: Done"
    )
