"""LLM judges: provider separation, JSON answers and the judge transcript."""

import json
import re
from collections.abc import Iterable
from typing import Any

from superdialog.llm.provider import LLMProvider

from .events import EpisodeEvent


class ConfigError(ValueError):
    """The run is misconfigured; raised before any episode starts."""


# Bare model names (no ``provider/`` prefix) mapped to their provider.
_BARE_PREFIXES = (
    ("gpt", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("claude", "anthropic"),
    ("gemini", "gemini"),
)


def provider_of(model: str) -> str:
    """Provider of a model URI: ``openai/gpt-4.1`` and ``gpt-4.1`` -> ``openai``."""
    head, sep, _ = model.partition("/")
    if sep:
        return head.lower()
    bare = model.lower()
    return next((p for prefix, p in _BARE_PREFIXES if bare.startswith(prefix)), bare)


def check_judge_provider(
    judge_model: str, agent_models: Iterable[str], *, allow_same: bool = False
) -> None:
    """Refuse a judge that shares a provider with the agent (EVA reports bias).

    Raises:
        ConfigError: unless ``allow_same`` overrides it explicitly.
    """
    if allow_same:
        return
    judge = provider_of(judge_model)
    shared = sorted({m for m in agent_models if provider_of(m) == judge})
    if shared:
        raise ConfigError(
            f"judge model {judge_model!r} has the same provider ({judge}) as the "
            f"agent's {shared}; pick another judge provider or set "
            "allow_same_judge_provider: true"
        )


def parse_json(text: str) -> Any:
    """Parse a judge's JSON answer, tolerating code fences and stray prose."""
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        start = min((i for i in (body.find("{"), body.find("[")) if i >= 0), default=-1)
        end = max(body.rfind("}"), body.rfind("]"))
        if start < 0 or end <= start:
            raise
        return json.loads(body[start : end + 1])


class Judge:
    """Sends one rendered judge prompt and returns the parsed JSON answer."""

    def __init__(self, llm: LLMProvider, *, opts: dict[str, Any] | None = None):
        self._llm = llm
        self._opts = opts or {}

    async def ask(self, prompt: str) -> Any:
        """Ask once; a non-JSON answer raises ``json.JSONDecodeError``."""
        messages = [{"role": "user", "content": prompt}]
        result = await self._llm.complete(messages, **self._opts)
        return parse_json(result.text or "")


def judge_trace(events: list[EpisodeEvent]) -> str:
    """The episode as EVA's ``format_transcript_with_tools`` lays it out.

    Turn 0 is the greeting; each caller utterance opens the next turn.
    """
    blocks: list[list[str]] = [["Turn 0:"]]
    for e in events:
        if e.actor == "user" and e.kind == "utterance":
            blocks.append([f"Turn {len(blocks)}:"])
        line = _trace_line(e)
        if line:
            blocks[-1].append(line)
    return "\n\n".join("\n".join(b) for b in blocks)


def _trace_line(e: EpisodeEvent) -> str | None:
    p = e.payload
    if e.kind == "utterance" and e.actor in ("user", "agent"):
        role = "user" if e.actor == "user" else "assistant"
        return f"  {role}: {p.get('text', '')}"
    if e.kind == "tool_call":
        return f"  tool_call: {p.get('tool', '')}({p.get('args', {})})"
    if e.kind == "tool_result":
        result = p.get("data") if p.get("ok") else p.get("error")
        return f"  tool_response: {p.get('tool', '')}: {result}"
    return None
