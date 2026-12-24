"""A caller answer split into fragments must be routed once, not per fragment.

Live symptom (a recruitment call): the caller said "नहीं। अभी नहीं। मैं सोचूँगा।"
with short breaths; the speech layer sent three turns a few ms apart. Each
fragment was routed on its own (not interested -> busy -> goodbye) before the
agent said a word, and the call ended in silence. When a new fragment arrives
before the agent has spoken any reply to the previous one, the previous
fragment's state effects are rewound so the Director routes the caller's
whole answer once.
"""

import asyncio
import json

import anyio

from superdialog.playbook import PlaybookAgent
from superdialog.playbook import agent as agent_mod
from superdialog.playbook.events import RevertEvent, UtteranceEvent
from superdialog.playbook.models import Playbook
from tests.playbook.test_toolexec import FakeHttp

_YAML = """
persona: "You are a telecaller."
guidelines:
  supervisor: false
journeys:
  main:
    checkpoints:
      - id: pitch
        goal: "Pitch the car"
        gate: soft
        guidance: "Pitch the car."
        advance_when:
          - {when: "caller declines", judge: llm, to: main.decline}
          - {when: "caller will think about it", judge: llm, to: main.think}
      - id: think
        goal: "Ask what holds him back"
        gate: soft
        guidance: "Ask what is holding him back."
        advance_when:
          - {when: "caller answered", judge: llm, to: main.decline}
      - id: decline
        terminal: true
        outcome: declined
        say_verbatim: "Theek hai ji, dhanyavaad."
"""


class _SeqDirector:
    """Director fake: one verdict per call, in order (the last one repeats)."""

    def __init__(self, verdicts: list[dict]) -> None:
        self.verdicts = verdicts
        self.calls = 0

    async def complete(self, messages, **kwargs) -> str:
        v = self.verdicts[min(self.calls, len(self.verdicts) - 1)]
        self.calls += 1
        return json.dumps(v)


class _SlowTalker:
    """Talker fake that waits ``first_delay`` before its first token."""

    def __init__(self, tokens: list[str], first_delay: float) -> None:
        self.tokens = tokens
        self.first_delay = first_delay

    async def stream(self, messages, **kwargs):
        await anyio.sleep(self.first_delay)
        for t in self.tokens:
            yield t


def _verdict(to: str | None) -> dict:
    return {"slots": {}, "advance": to, "note": None}


def _agent(
    director: _SeqDirector, first_delay: float
) -> tuple[PlaybookAgent, _SlowTalker]:
    talker = _SlowTalker(["Kya", " soch", " rahe", " hain?"], first_delay)
    agent = PlaybookAgent(
        playbook=Playbook.from_yaml(_YAML),
        talker_llm=talker,
        director_llm=director,
        http=FakeHttp([]),
    )
    return agent, talker


async def _barged_in_before_any_speech(agent: PlaybookAgent, text: str) -> None:
    """Start a turn, then cut it off (caller keeps talking) before any reply."""
    gen = agent.stream_turn(text)
    step = asyncio.ensure_future(gen.__anext__())
    await asyncio.sleep(0.05)  # Director has routed; Talker has not spoken
    assert not step.done()
    step.cancel()
    try:
        await step
    except (asyncio.CancelledError, StopAsyncIteration):
        pass
    await gen.aclose()


def _user_texts(agent: PlaybookAgent) -> list[str]:
    return [
        e.text
        for e in agent.runtime.log.events
        if isinstance(e, UtteranceEvent) and e.role == "user"
    ]


async def test_unanswered_fragment_is_rerouted_with_the_rest_of_the_answer() -> None:
    director = _SeqDirector([_verdict("main.decline"), _verdict("main.think")])
    agent, talker = _agent(director, first_delay=0.5)
    await agent.runtime.start()

    await _barged_in_before_any_speech(agent, "नहीं।")
    assert agent.runtime.state.ended  # the fragment alone ended the call

    talker.first_delay = 0.0
    result = await agent.turn("मैं इस बारे में सोचूँगा।")

    # The first fragment's routing is undone; the whole answer routed once.
    assert not agent.runtime.state.ended
    assert agent.runtime.state.checkpoint_id == "main.think"
    assert any(isinstance(e, RevertEvent) for e in agent.runtime.log.events)
    # Both fragments stay in the transcript: the caller said them.
    assert _user_texts(agent) == ["नहीं।", "मैं इस बारे में सोचूँगा।"]
    assert "Kya soch rahe hain?" in result.text


async def test_answered_turn_is_never_rewound() -> None:
    director = _SeqDirector([_verdict("main.think"), _verdict("main.decline")])
    agent, _talker = _agent(director, first_delay=0.0)
    await agent.runtime.start()

    await agent.turn("main sochunga")  # the agent replied in full
    await agent.turn("bas, nahi chahiye")

    assert not any(isinstance(e, RevertEvent) for e in agent.runtime.log.events)
    assert agent.runtime.state.checkpoint_id == "main.decline"


async def test_fragment_after_the_window_is_a_new_turn(monkeypatch) -> None:
    monkeypatch.setattr(agent_mod, "_FRAGMENT_WINDOW_S", 0.0)
    director = _SeqDirector([_verdict("main.think"), _verdict("main.decline")])
    agent, talker = _agent(director, first_delay=0.5)
    await agent.runtime.start()

    await _barged_in_before_any_speech(agent, "main sochunga")
    talker.first_delay = 0.0
    await agent.turn("nahi chahiye")

    assert not any(isinstance(e, RevertEvent) for e in agent.runtime.log.events)
    assert agent.runtime.state.checkpoint_id == "main.decline"
