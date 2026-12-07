"""Offline fakes shared by the VoiceEnv tests: agent, LLM, judge, specs."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from superdialog.llm.provider import CompletionResult
from superdialog.voiceenv.events import EpisodeEvent, EpisodeLog
from superdialog.voiceenv.spec import EpisodeSpec

SPEC: dict[str, Any] = {
    "schema": "voiceenv/v1",
    "id": "clinic.book",
    "seed": 7,
    "clock": "2026-12-07T10:30:00+05:30",
    "agent": {"kind": "playbook", "ref": "clinic"},
    "user": {
        "goal": "Book a cleaning on Friday",
        "decision_tree": {
            "must_have_criteria": ["the slot is on Friday"],
            "resolution_condition": "the agent gives a booking reference",
            "failure_condition": "no Friday slot is offered",
        },
        "facts": {"name": "Asha"},
        "persona": {"behavior": "brief and polite", "language": "English"},
        "opening": "Hi, I want a cleaning",
    },
    "world": {
        "fixture": "fixtures/clinic.json",
        "tools": "sandbox",
        "expected_final_state": {"bookings": {"b1": {"day": "friday"}}},
    },
    "transport": "text",
    "oracle": {"forbidden": ["claims_booking_without_receipt"]},
    "budgets": {"max_turns": 6, "max_duration_s": 30},
    "trials": 3,
}


def spec(**overrides: Any) -> EpisodeSpec:
    """The clinic spec with top-level keys replaced."""
    return EpisodeSpec.model_validate({**SPEC, **overrides})


def write_env(root: Path, specs: list[dict[str, Any]], **env: Any) -> Path:
    """An env dir with ``env.yaml``, the fixture and one file per spec."""
    (root / "scenarios").mkdir(parents=True)
    (root / "fixtures").mkdir()
    (root / "fixtures" / "clinic.json").write_text(json.dumps({"bookings": {}}))
    config = {"agent_model": "openai/gpt-4.1-mini", "user_model": "openai/x", **env}
    (root / "env.yaml").write_text(yaml.safe_dump(config))
    for data in specs:
        (root / "scenarios" / f"{data['id']}.yaml").write_text(yaml.safe_dump(data))
    return root


class FakeEndpoint:
    """A ConversationEndpoint that replies from a function of the user text."""

    def __init__(
        self,
        reply: Callable[[str], str] = lambda text: f"echo: {text}",
        *,
        greeting: str = "Hello, clinic here.",
        events: list[tuple[str, str, dict[str, Any]]] | None = None,
        end_after: int | None = None,
    ) -> None:
        self._reply = reply
        self._greeting = greeting
        self._events = list(events or [])
        self._end_after = end_after
        self.sent: list[str] = []

    async def start(self) -> str:
        return self._greeting

    async def turn(self, text: str) -> str:
        self.sent.append(text)
        return self._reply(text)

    def reset(self) -> None:
        self.sent = []

    @property
    def ended(self) -> bool:
        return self._end_after is not None and len(self.sent) >= self._end_after

    def drain_events(self) -> list[tuple[str, str, dict[str, Any]]]:
        events, self._events = self._events, []
        return events


class FakeLLM:
    """An LLMProvider returning queued results; records every call."""

    def __init__(self, *results: CompletionResult | Exception) -> None:
        self._results = list(results)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self, messages: list[dict[str, Any]], tools: Any = None, **opts: Any
    ) -> CompletionResult:
        self.calls.append({"messages": messages, "tools": tools, "opts": opts})
        result = self._results.pop(0) if len(self._results) > 1 else self._results[0]
        if isinstance(result, Exception):
            raise result
        return result

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def said(text: str = "", *tools: str) -> CompletionResult:
    """A completion that says ``text`` and calls ``tools`` (OpenAI shape)."""
    calls = [{"function": {"name": t, "arguments": "{}"}} for t in tools]
    return CompletionResult(text=text, tool_calls=calls, metadata={})


class FakeJudge:
    """A Judge answering by prompt prefix; records every prompt."""

    def __init__(self, answer: Callable[[str], Any]) -> None:
        self._answer = answer
        self.prompts: list[str] = []

    async def ask(self, prompt: str) -> Any:
        self.prompts.append(prompt)
        result = self._answer(prompt)
        if isinstance(result, Exception):
            raise result
        return result


def good_judge(prompt: str) -> Any:
    """Top marks for every EVA judge prompt."""
    if "conciseness and voice-appropriateness" in prompt:
        return [{"turn_id": 0, "rating": 3, "failure_modes": []}]
    if "determining whether a simulated user" in prompt:
        return {"rating": 1, "corruption_analysis": {}}
    return {"rating": 3, "dimensions": {}}


def events(
    tmp_path: Path, *items: tuple[str, str, dict[str, Any]]
) -> list[EpisodeEvent]:
    """A logged event list from ``(actor, kind, payload)`` tuples."""
    log = EpisodeLog("ep", tmp_path / f"ev-{len(list(tmp_path.iterdir()))}.jsonl")
    for actor, kind, payload in items:
        log.emit(actor, kind, payload)  # type: ignore[arg-type]
    return log.events
