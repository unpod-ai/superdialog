"""PlaybookAgent: the Playbook engine behind the public Agent protocol."""

from typing import AsyncIterator

import anyio
import pytest

from superdialog.agent import Agent, TurnResult
from superdialog.playbook import EventLog, PlaybookAgent
from superdialog.playbook.events import (
    EnvWriteEvent,
    SpeechCorrectionEvent,
    UtteranceEvent,
)
from superdialog.playbook.models import Playbook
from superdialog.playbook.talker import StreamsLLM
from tests.playbook.test_director import CannedLLM
from tests.playbook.test_models import MINIMAL_YAML
from tests.playbook.test_talker import StreamLLM
from tests.playbook.test_toolexec import FakeHttp

_IDLE_VERDICT: dict = {"slots": {}, "advance": None, "note": None}


class SpyStreamLLM(StreamLLM):
    """StreamLLM that records the messages passed to each stream() call."""

    def __init__(self, chunks: list[str]) -> None:
        super().__init__(chunks)
        self.prompts: list[list[dict]] = []

    async def stream(self, messages, **kwargs):
        self.prompts.append(messages)
        async for c in super().stream(messages, **kwargs):
            yield c


class SlowStreamLLM:
    """Talker LLM that sleeps between tokens so a barge-in lands mid-stream."""

    def __init__(self, chunks: list[str], delay: float = 0.05) -> None:
        self.chunks = chunks
        self.delay = delay

    async def stream(self, messages: list[dict], **kwargs: object) -> AsyncIterator:
        for c in self.chunks:
            yield c
            await anyio.sleep(self.delay)


def _agent(
    verdict: dict | None = None,
    http_responses: list[tuple[int, dict]] | None = None,
    talker_llm: StreamsLLM | None = None,
) -> PlaybookAgent:
    agent = PlaybookAgent(
        playbook=Playbook.from_yaml(MINIMAL_YAML),
        talker_llm=talker_llm or StreamLLM(["Which", " city?"]),
        director_llm=CannedLLM(verdict or _IDLE_VERDICT),
        http=FakeHttp(http_responses or []),
    )
    # MINIMAL_YAML's hold tool URL is "{{ env.API_BASE_URL }}/slots/hold"; seed a
    # real base so it renders a valid absolute URL (a schemeless "/slots/hold"
    # is rejected by the tool executor's SSRF guard and would never leave httpx).
    agent.runtime.log.append(
        EnvWriteEvent(key="API_BASE_URL", value="https://api.test")
    )
    return agent


def test_satisfies_agent_protocol() -> None:
    assert isinstance(_agent(), Agent)


def test_allow_private_hosts_threads_agent_to_executor() -> None:
    # Strict by default, and the opt-in flows PlaybookAgent → PlaybookRuntime →
    # ToolExecutor so a single constructor arg governs the SSRF guard.
    assert _agent().runtime._executor._allow_private_hosts is False
    permissive = PlaybookAgent(
        playbook=Playbook.from_yaml(MINIMAL_YAML),
        talker_llm=StreamLLM(["hi"]),
        director_llm=CannedLLM(_IDLE_VERDICT),
        http=FakeHttp([]),
        allow_private_hosts=True,
    )
    assert permissive.runtime._executor._allow_private_hosts is True


async def test_turn_returns_text_and_metadata() -> None:
    agent = _agent()
    result = await agent.turn("hello")
    assert isinstance(result, TurnResult)
    assert result.text == "Which city?"
    assert result.metadata["checkpoint"] == "booking.collect"


async def test_streaming_turn_yields_real_chunks() -> None:
    agent = _agent()
    result = await agent.turn("hello", stream=True)
    assert not isinstance(result, TurnResult)
    chunks = [c async for c in result]
    assert [c.text for c in chunks if c.text] == ["Which", " city?"]
    assert chunks[-1].done


async def test_turn_stamps_caller_language() -> None:
    agent = _agent()
    async for _ in agent.stream_turn("namaste", language="hi"):
        pass
    users = [e for e in agent.event_log.events if getattr(e, "role", None) == "user"]
    assert users[-1].language == "hi"
    assert agent.runtime.state.language == "hi"


async def test_chat_ctx_round_trip() -> None:
    agent = _agent()
    await agent.turn("hello")
    ctx = agent.chat_ctx
    agent2 = _agent()
    agent2.load_chat_ctx(ctx)
    assert agent2.chat_ctx.items == ctx.items


def test_assist_logs_system_message() -> None:
    agent = _agent()
    agent.assist("note")
    assert any(
        e.role == "system" and e.text == "note" for e in agent.runtime.state.transcript
    )


async def test_talker_speech_logged() -> None:
    agent = _agent()
    await agent.turn("hello")
    spoken = [
        e
        for e in agent.runtime.log.events
        if isinstance(e, UtteranceEvent)
        and e.role == "assistant"
        and e.text == "Which city?"
    ]
    assert len(spoken) == 1  # exactly once — never duplicated
    assert spoken[0].spoke_from_version is not None


async def test_event_log_round_trip() -> None:
    agent = _agent()
    await agent.turn("hello")
    restored = EventLog.from_jsonl(agent.event_log.to_jsonl())
    assert restored.version == agent.event_log.version
    agent2 = _agent()
    agent2.load_event_log(restored)
    assert agent2.runtime.state.checkpoint_id == agent.runtime.state.checkpoint_id


async def test_barge_in_aborts_cleanly() -> None:
    """aclose() mid-stream: no leak, partial speech logged, agent usable."""
    agent = _agent(
        verdict={"slots": {"city": "Pune"}, "advance": None, "note": None},
        talker_llm=SlowStreamLLM(["Where", " to", " today?"]),
    )
    gen = await agent.turn("hello", stream=True)
    assert not isinstance(gen, TurnResult)
    first = await gen.__anext__()  # consume exactly one live chunk
    assert first.text == "Where"
    await gen.aclose()  # barge-in: must return normally, nothing escapes
    partial = [
        e
        for e in agent.runtime.log.events
        if isinstance(e, UtteranceEvent) and e.role == "assistant" and e.text == "Where"
    ]
    assert len(partial) == 1  # partial talker speech logged exactly once
    assert partial[0].spoke_from_version is not None
    # The Director's decision from the aborted turn landed (shielded).
    assert agent.runtime.state.slots["city"].value == "Pune"
    version_after_abort = agent.runtime.log.version
    # The runtime is still usable: a follow-up non-streaming turn works.
    result = await agent.turn("Pune please")
    assert isinstance(result, TurnResult)
    assert agent.runtime.log.version > version_after_abort


async def test_barge_in_from_foreign_task() -> None:
    """aclose() driven from a DIFFERENT task than drove the stream must not
    raise.

    Regression: the production barge-in path (the asyncgen finalizer /
    host teardown) closes the generator from a foreign task. An anyio task
    group / cancel scope is task-affine — exiting it from a foreign task
    raises ``RuntimeError: Attempted to exit cancel scope in a different
    task than it was entered in``. The same-task test above never exercised
    this. The Director's shielded decision must still land.
    """
    agent = _agent(
        verdict={"slots": {"city": "Pune"}, "advance": None, "note": None},
        talker_llm=SlowStreamLLM(["Where", " to", " today?"]),
    )
    gen = await agent.turn("hello", stream=True)
    assert not isinstance(gen, TurnResult)
    first = await gen.__anext__()  # consume one live chunk; gen suspends mid-stream
    assert first.text == "Where"

    # Close from a separate task — the production failure mode. (aclose()
    # returns an async_generator_athrow, not a coroutine, so wrap it.)
    async def _close() -> None:
        await gen.aclose()

    async with anyio.create_task_group() as tg:
        tg.start_soon(_close)
    # Nothing escaped, and the shielded Director decision still landed.
    assert agent.runtime.state.slots["city"].value == "Pune"
    partial = [
        e
        for e in agent.runtime.log.events
        if isinstance(e, UtteranceEvent) and e.role == "assistant" and e.text == "Where"
    ]
    assert len(partial) == 1  # partial talker speech logged exactly once
    # The runtime is still usable afterward.
    result = await agent.turn("Pune please")
    assert isinstance(result, TurnResult)


async def test_load_event_log_via_public_seam() -> None:
    """load_log swaps equal-length distinct logs without cache poison."""
    agent = _agent()
    log_a = EventLog()
    log_a.append(UtteranceEvent(role="user", text="alpha"))
    log_b = EventLog()
    log_b.append(UtteranceEvent(role="user", text="beta"))
    agent.load_event_log(log_a)
    assert agent.runtime.state.transcript[-1].text == "alpha"  # cache primed
    # Equal-length swap: the version check alone cannot tell A from B.
    agent.load_event_log(log_b)
    assert agent.runtime.state.transcript[-1].text == "beta"


async def test_turn_includes_pass_through() -> None:
    agent = _agent(
        verdict={
            "slots": {"city": "Pune", "date": "2026-06-12"},
            "advance": "booking.confirm",
            "note": None,
        },
        http_responses=[(200, {"data": {"hold_id": "h1"}})],
    )
    result = await agent.turn("Pune tomorrow")
    assert isinstance(result, TurnResult)
    # The Director advanced this turn, so the Talker's stale "Which city?"
    # is suppressed from the final text; the verbatim pass-through stands.
    assert "Which city?" not in result.text
    assert "held" in result.text
    assert result.metadata["ended"] is True
    assert result.metadata["outcome"] == "confirmed"


async def test_talker_sees_current_user_turn() -> None:
    """The Talker's prompt must contain the CURRENT user utterance, not lag."""
    spy = SpyStreamLLM(["Which", " city?"])
    agent = _agent(talker_llm=spy)  # idle verdict, soft collect gate
    await agent.turn("I want a massage")
    assert spy.prompts, "Talker stream was never called"
    user_msgs = [m["content"] for m in spy.prompts[-1] if m["role"] == "user"]
    assert any("I want a massage" in c for c in user_msgs)


async def test_user_utterance_logged_once() -> None:
    """The user utterance is appended exactly once across a streaming turn."""
    agent = _agent()
    await agent.turn("hello")
    users = [
        e
        for e in agent.runtime.log.events
        if isinstance(e, UtteranceEvent) and e.role == "user" and e.text == "hello"
    ]
    assert len(users) == 1


async def test_advance_suppresses_stale_reply() -> None:
    """An advancing turn drops the stale Talker question from Turn.text."""
    agent = _agent(
        verdict={
            "slots": {"city": "Pune", "date": "2026-06-12"},
            "advance": "booking.confirm",
            "note": None,
        },
        http_responses=[(200, {"data": {"hold_id": "h1"}})],
    )
    result = await agent.turn("Pune tomorrow")
    assert isinstance(result, TurnResult)
    assert "held" in result.text  # pass-through verbatim present
    assert "city?" not in result.text  # stale collect question suppressed


def test_agent_hold_timeout_resolves_from_playbook_policies() -> None:
    pb = Playbook.from_yaml(
        MINIMAL_YAML.replace("policies:", "policies:\n  hold_timeout: 2.5")
    )
    agent = PlaybookAgent(
        playbook=pb,
        talker_llm=StreamLLM([]),
        director_llm=CannedLLM({"slots": {}, "advance": None, "note": None}),
        http=FakeHttp([]),
    )
    assert agent._talker._hold_timeout == 2.5


def test_agent_explicit_hold_timeout_wins_over_policies() -> None:
    agent = _agent()
    assert agent._talker._hold_timeout == 4.0  # playbook default
    explicit = PlaybookAgent(
        playbook=Playbook.from_yaml(MINIMAL_YAML),
        talker_llm=StreamLLM([]),
        director_llm=CannedLLM({"slots": {}, "advance": None, "note": None}),
        http=FakeHttp([]),
        hold_timeout=1.5,
    )
    assert explicit._talker._hold_timeout == 1.5


def test_agent_forwards_filler_and_hold_line_to_talker() -> None:
    from superdialog.playbook.talker import FILLER, HOLD_LINE

    def provider(_s) -> str:
        return "एक second…"

    explicit = PlaybookAgent(
        playbook=Playbook.from_yaml(MINIMAL_YAML),
        talker_llm=StreamLLM([]),
        director_llm=CannedLLM({"slots": {}, "advance": None, "note": None}),
        http=FakeHttp([]),
        filler=provider,
        hold_line=provider,
    )
    assert explicit._talker._filler is provider
    assert explicit._talker._hold_line is provider
    # Omitted → Talker built-in defaults stay.
    default = _agent()
    assert default._talker._filler == FILLER
    assert default._talker._hold_line == HOLD_LINE


def test_agent_uses_playbook_policies_filler_when_no_explicit_arg() -> None:
    pb = Playbook.from_yaml(MINIMAL_YAML)
    pb.policies.filler = "एक सेकंड…"
    pb.policies.hold_line = "थोड़ा समय लग रहा है…"
    agent = PlaybookAgent(
        playbook=pb,
        talker_llm=StreamLLM([]),
        director_llm=CannedLLM({"slots": {}, "advance": None, "note": None}),
        http=FakeHttp([]),
    )
    assert agent._talker._filler == "एक सेकंड…"
    assert agent._talker._hold_line == "थोड़ा समय लग रहा है…"

    # Explicit constructor arg still wins over the playbook's authored line.
    explicit = PlaybookAgent(
        playbook=pb,
        talker_llm=StreamLLM([]),
        director_llm=CannedLLM({"slots": {}, "advance": None, "note": None}),
        http=FakeHttp([]),
        filler="explicit filler",
    )
    assert explicit._talker._filler == "explicit filler"
    assert explicit._talker._hold_line == "थोड़ा समय लग रहा है…"


class SlowDirectorLLM(CannedLLM):
    """Director stub that outlasts the barrier so the filler is spoken."""

    async def complete(self, messages, **kwargs) -> str:
        await anyio.sleep(0.3)
        return await super().complete(messages, **kwargs)


async def test_barrier_filler_streamed_but_never_logged() -> None:
    """E9b: the filler reaches the caller but not the logged transcript."""
    from superdialog.playbook.talker import FILLER

    # Make the entry checkpoint hard so the barrier engages on turn one.
    hard_yaml = MINIMAL_YAML.replace("gate: soft", "gate: hard", 1)
    agent = PlaybookAgent(
        playbook=Playbook.from_yaml(hard_yaml),
        talker_llm=StreamLLM(["Which", " city?"]),
        director_llm=SlowDirectorLLM(_IDLE_VERDICT),
        http=FakeHttp([]),
        barrier_timeout=0.05,  # director (0.3s) outlives the barrier → filler
        hold_timeout=2.0,  # a CI stall cannot route to the hold line
    )
    streamed = ""
    async for chunk in agent.stream_turn("hello"):
        streamed += chunk.text or ""
    assert FILLER in streamed  # the caller heard the filler
    assistant = [
        e
        for e in agent.runtime.log.events
        if isinstance(e, UtteranceEvent) and e.role == "assistant"
    ]
    assert assistant, "assistant utterance was not logged"
    assert FILLER not in assistant[-1].text  # transcript stays clean
    assert assistant[-1].text == "Which city?"


def test_apply_memory_seeds_summary_event() -> None:
    from superdialog.playbook.events import SummaryEvent

    agent = _agent()
    agent.apply_memory("Caller is a returning member; last call was about a refund.")
    summaries = [e for e in agent.runtime.log.events if isinstance(e, SummaryEvent)]
    assert summaries and "returning member" in summaries[-1].text
    assert agent.runtime.state.summary == summaries[-1].text


# --- barge-in: mark_interrupted truncates the last assistant utterance --------


async def _assistant_events(agent):
    return [
        e
        for e in agent.runtime.log.events
        if isinstance(e, UtteranceEvent) and e.role == "assistant"
    ]


async def test_mark_interrupted_truncates_and_refolds():
    agent = _agent()  # talker streams "Which city?", IDLE verdict → utterance logged
    await agent.turn("hi")
    assert await _assistant_events(agent)  # precondition

    agent.mark_interrupted("Which")

    # Mechanism update (G38): append-only — the logged UtteranceEvent keeps
    # what was GENERATED; the fold's transcript shows what was DELIVERED.
    last = (await _assistant_events(agent))[-1]
    assert last.text == "Which city?"
    # The append bumped log.version, so runtime.state refolds naturally and
    # the Director's next-turn transcript sees the cut.
    tx = [m for m in agent.runtime.state.transcript if m.role == "assistant"]
    assert tx[-1].text == "Which [interrupted by caller]"


async def test_mark_interrupted_appends_not_rewrites():
    agent = _agent()
    await agent.turn("hi")
    original = (await _assistant_events(agent))[-1]

    agent.mark_interrupted("heard prefix")

    correction = agent.runtime.log.events[-1]
    assert isinstance(correction, SpeechCorrectionEvent)
    assert correction.utterance_version == original.version
    # Original event object untouched — the log is append-only.
    assert (await _assistant_events(agent))[-1].text == original.text
    tx = [m for m in agent.runtime.state.transcript if m.role == "assistant"]
    assert tx[-1].text == "heard prefix [interrupted by caller]"


async def test_mark_interrupted_without_heard_text_tags_existing():
    agent = _agent()
    await agent.turn("hi")
    agent.mark_interrupted()  # no prefix → keep text, just tag it
    # Behavioral surface is the transcript, not the logged event (G38).
    tx = [m for m in agent.runtime.state.transcript if m.role == "assistant"]
    assert tx[-1].text.startswith("Which city?")
    assert tx[-1].text.endswith("[interrupted by caller]")


async def test_mark_interrupted_noop_without_assistant_utterance():
    agent = _agent()
    agent.mark_interrupted("x")  # no turn yet → nothing to correct, must not raise
    assert not await _assistant_events(agent)
    assert not any(
        isinstance(e, SpeechCorrectionEvent) for e in agent.runtime.log.events
    )


async def test_mark_interrupted_noop_when_turn_logged_no_utterance():
    """All-filler barge-in logs no assistant utterance this turn; the backward
    scan must NOT reach back and rewrite the PREVIOUS turn's record."""
    agent = _agent()
    await agent.turn("hi")  # previous turn: logs assistant "Which city?"
    # Log state after an all-filler barge-in: this turn's user utterance is
    # appended (agent.py does so before the barrier) but no assistant
    # utterance follows — every talker chunk was filler.
    agent.runtime.log.append(UtteranceEvent(role="user", text="hello again"))
    agent.mark_interrupted("One mo")
    last = (await _assistant_events(agent))[-1]
    assert last.text == "Which city?"  # previous turn untouched
    # No correction appended (G38): the scan stops at this turn's user
    # utterance before reaching the previous turn's assistant record.
    assert not any(
        isinstance(e, SpeechCorrectionEvent) for e in agent.runtime.log.events
    )
    tx = [m for m in agent.runtime.state.transcript if m.role == "assistant"]
    assert tx[-1].text == "Which city?"


async def test_hold_line_only_turn_streams_but_logs_nothing():
    """Director never settles: hold line streamed, no utterance logged,
    Turn.text empty — the canned line never enters the transcript."""
    from superdialog.playbook.talker import HOLD_LINE

    hard_yaml = MINIMAL_YAML.replace("gate: soft", "gate: hard", 1)
    agent = PlaybookAgent(
        playbook=Playbook.from_yaml(hard_yaml),
        talker_llm=StreamLLM(["Which", " city?"]),
        director_llm=SlowDirectorLLM(_IDLE_VERDICT),  # 0.3s > barrier + hold
        http=FakeHttp([]),
        barrier_timeout=0.02,
        hold_timeout=0.1,
    )
    streamed = ""
    done = None
    async for chunk in agent.stream_turn("hello"):
        streamed += chunk.text or ""
        if chunk.done:
            done = chunk
    assert HOLD_LINE in streamed  # the caller heard the hold line
    assert not await _assistant_events(agent)  # canned lines never logged
    assert done is not None and done.turn.text == ""


# --- Supervisor resolution: default-on; guidelines.supervisor overrides ------


def _agent_for(yaml_text: str, **kwargs) -> PlaybookAgent:
    return PlaybookAgent(
        playbook=Playbook.from_yaml(yaml_text),
        talker_llm=StreamLLM(["hi"]),
        director_llm=CannedLLM(_IDLE_VERDICT),
        http=FakeHttp([]),
        **kwargs,
    )


def test_supervisor_default_on_under_v2() -> None:
    assert _agent_for(MINIMAL_YAML)._supervisor is not None


def test_supervisor_on_despite_legacy_flag() -> None:
    # Intended breaking change: legacy_continuity no longer keeps the
    # supervisor off — only an explicit guidelines.supervisor: false does.
    agent = _agent_for(MINIMAL_YAML + "\nlegacy_continuity: true\n")
    assert agent._supervisor is not None


def test_explicit_supervisor_false_wins_under_v2() -> None:
    yaml_text = MINIMAL_YAML + "\nguidelines:\n  supervisor: false\n"
    assert _agent_for(yaml_text)._supervisor is None


def test_explicit_supervisor_llm_always_wins() -> None:
    yaml_text = MINIMAL_YAML + "\nguidelines:\n  supervisor: false\n"
    agent = _agent_for(yaml_text, supervisor_llm=CannedLLM(_IDLE_VERDICT))
    assert agent._supervisor is not None


# --- _LLMTimer time-to-first-token -------------------------------------------


async def test_llm_timer_records_ttft_separately() -> None:
    from superdialog.playbook.agent import _LLMTimer

    class SlowFirstTokenLLM:
        async def stream(self, messages, **kw):
            await anyio.sleep(0.03)  # 30ms to first token
            yield "first"
            yield "rest"  # immediate

    timer = _LLMTimer(SlowFirstTokenLLM())
    async for _ in timer.stream([]):
        pass
    stats = timer.stats
    assert stats["ttft_mean_ms"] >= 25
    assert stats["ttft_p95_ms"] >= 25
    # ttft strictly <= total stream duration
    assert stats["ttft_mean_ms"] <= stats["mean_ms"]


async def test_llm_timer_stats_without_streams_have_no_ttft_keys() -> None:
    """A timer used only for complete() (director) must not emit ttft keys."""
    from superdialog.playbook.agent import _LLMTimer

    class CompleteOnlyLLM:
        async def complete(self, messages, **kw):
            return "done"

    timer = _LLMTimer(CompleteOnlyLLM())
    await timer.complete([])
    stats = timer.stats
    assert stats["calls"] == 1
    assert "ttft_mean_ms" not in stats
    assert "ttft_p95_ms" not in stats


# --- Traversal source: real playbook file wins over host label ----------------


def test_traversal_source_prefers_playbook_file_over_host_label() -> None:
    pb = Playbook.from_yaml(MINIMAL_YAML)
    with_path = pb.model_copy(update={"source_path": "/x/westgate.yaml"})

    def _agent(playbook: Playbook, **kwargs) -> PlaybookAgent:
        return PlaybookAgent(
            playbook=playbook,
            talker_llm=StreamLLM(["hi"]),
            director_llm=CannedLLM(_IDLE_VERDICT),
            http=FakeHttp([]),
            **kwargs,
        )

    assert (
        _agent(with_path, traversal_source="static-label")._traversal_source
        == "westgate.yaml"
    )
    assert _agent(pb, traversal_source="static-label")._traversal_source == (
        "static-label"
    )
    assert _agent(pb)._traversal_source == ""


_GOODBYE_YAML = """
persona: "You are a booking assistant."
journeys:
  main:
    checkpoints:
      - id: ask
        goal: "Ask if anything else"
        guidance: "Ask if they need anything else."
        advance_when:
          - {when: "caller is done", judge: llm, to: main.close}
      - id: close
        terminal: true
        outcome: done
        say_verbatim: "Thank you, goodbye."
"""


async def _spoken(agent: PlaybookAgent, text: str) -> list[str]:
    return [c.text async for c in agent.stream_turn(text) if c.text]


async def test_gated_terminal_verbatim_is_spoken_once() -> None:
    # The default (hard) gate makes the Talker wait for the Director, so it
    # renders the terminal step's say_verbatim itself; the runtime's copy of
    # the same line in pass-through must not be spoken a second time.
    agent = PlaybookAgent(
        playbook=Playbook.from_yaml(_GOODBYE_YAML),
        talker_llm=StreamLLM(["Anything", " else?"]),
        director_llm=CannedLLM({"slots": {}, "advance": "main.close", "note": None}),
        http=FakeHttp([]),
    )
    spoken = "".join(await _spoken(agent, "no, that's all"))
    assert spoken.count("Thank you, goodbye.") == 1


async def test_pass_through_after_talker_speech_is_space_separated() -> None:
    # A soft step speaks speculatively; the pass-through that follows must not
    # be glued onto the Talker's last word ("hain" + "Koi" -> "hainKoi").
    yaml_text = _GOODBYE_YAML.replace(
        '        goal: "Ask if anything else"',
        '        goal: "Ask if anything else"\n        gate: soft',
    )
    agent = PlaybookAgent(
        playbook=Playbook.from_yaml(yaml_text),
        talker_llm=StreamLLM(["Anything", " else?"]),
        director_llm=CannedLLM({"slots": {}, "advance": "main.close", "note": None}),
        http=FakeHttp([]),
    )
    spoken = "".join(await _spoken(agent, "no, that's all"))
    assert "Thank you, goodbye." in spoken
    assert "?Thank" not in spoken


# -- A Director advance landing mid-reply --------------------------------------
#
# Live calls (soft steps) speak speculatively from the pre-advance step. When
# the Director's advance landed while the Talker was mid-sentence, the stream
# was cut on the spot ("सर, weekly rent plan" -- then nothing) and, with no
# say_verbatim on the new step, nothing else was said: the caller heard half a
# sentence and silence until he spoke again.

_TWO_STEP_YAML = """
persona: "You are a telecaller."
journeys:
  main:
    checkpoints:
      - id: plans
        goal: "Explain the plans"
        gate: soft
        guidance: "Explain the plans."
        advance_when:
          - {when: "caller understood the plans", judge: llm, to: main.visit}
      - id: visit
        goal: "Book an office visit"
        gate: soft
        guidance: "Ask which day he can come."
        advance_when:
          - {when: "caller gave a day", judge: llm, to: main.close}
      - id: close
        terminal: true
        outcome: done
        say_verbatim: "Thank you, goodbye."
"""


class _ScriptedStreamLLM:
    """Talker fake: one scripted token list per stream() call, with a delay."""

    def __init__(self, scripts: list[list[str]], delay: float = 0.02) -> None:
        self.scripts = scripts
        self.delay = delay
        self.calls = 0

    async def stream(self, messages, **kwargs):
        tokens = self.scripts[min(self.calls, len(self.scripts) - 1)]
        self.calls += 1
        for t in tokens:
            await anyio.sleep(self.delay)
            yield t


class _SlowDirector(CannedLLM):
    """Director fake that answers after ``delay`` seconds."""

    def __init__(self, payload: dict, delay: float) -> None:
        super().__init__(payload)
        self.delay = delay

    async def complete(self, messages, **kwargs) -> str:
        await anyio.sleep(self.delay)
        return await super().complete(messages, **kwargs)


def _advance_agent(talker: _ScriptedStreamLLM, director_delay: float) -> PlaybookAgent:
    return PlaybookAgent(
        playbook=Playbook.from_yaml(_TWO_STEP_YAML),
        talker_llm=talker,
        director_llm=_SlowDirector(
            {"slots": {}, "advance": "main.visit", "note": None}, director_delay
        ),
        http=FakeHttp([]),
    )


_STALE = ["Weekly", " plan", " mein", " sirf", " kiraya", " hai.", " Aur", " ownership", " bataun?"]
_FRESH = ["Aap", " kis", " din", " office", " aa", " sakte", " hain?"]


async def test_advance_mid_sentence_finishes_the_sentence_then_speaks_new_step() -> None:
    talker = _ScriptedStreamLLM([_STALE, _FRESH])
    agent = _advance_agent(talker, director_delay=0.05)  # lands after ~2 tokens
    spoken = "".join(await _spoken(agent, "dono plan mein kya farak hai?"))
    # The sentence already begun is finished, never cut mid-word...
    assert "Weekly plan mein sirf kiraya hai." in spoken
    # ...the rest of the stale reply is dropped...
    assert "ownership" not in spoken
    # ...and the new step speaks, so the caller is never left in silence.
    assert "Aap kis din office aa sakte hain?" in spoken
    assert "hai.Aap" not in spoken  # space-separated, not glued
    assert agent.runtime.state.checkpoint_id == "main.visit"


async def test_advance_before_any_speech_speaks_the_new_step() -> None:
    talker = _ScriptedStreamLLM([_STALE, _FRESH], delay=0.05)
    agent = _advance_agent(talker, director_delay=0.0)  # lands before token 1
    spoken = "".join(await _spoken(agent, "theek hai"))
    assert "Weekly" not in spoken
    assert "Aap kis din office aa sakte hain?" in spoken


async def test_advance_mid_reply_logs_what_was_spoken() -> None:
    talker = _ScriptedStreamLLM([_STALE, _FRESH])
    agent = _advance_agent(talker, director_delay=0.05)
    result = await agent.turn("dono plan mein kya farak hai?")
    assistant = [
        e.text
        for e in agent.runtime.log.events
        if isinstance(e, UtteranceEvent) and e.role == "assistant"
    ]
    assert "ownership" not in " ".join(assistant)  # unspoken text never logged
    assert any("Aap kis din office" in t for t in assistant)
    assert "Aap kis din office aa sakte hain?" in result.text


# -- What the call has done is said before what comes next ---------------------
#
# A step that waits speaks from the step the Director has settled on. The lines of
# the steps passed on the way were said after it: the caller heard "Goodbye. All
# set, it is booked." A question asked that way was not in the log either.

_BOOKED_YAML = """
persona: "You are a booking assistant."
journeys:
  main:
    checkpoints:
      - id: ask
        goal: "Agree the booking"
        guidance: "Read it back."
        advance_when:
          - {when: "caller agrees", judge: llm, to: main.confirm}
      - id: confirm
        goal: "Confirm"
        auto: true
        say_verbatim: "All set, it is booked."
        advance_when:
          - {when: "said", judge: llm, to: main.NEXT}
      - id: more
        goal: "Anything else"
        guidance: "Ask if they need anything else."
        advance_when:
          - {when: "caller is done", judge: llm, to: main.close}
      - id: close
        terminal: true
        outcome: done
        say_verbatim: "Thank you, goodbye."
"""


def _booked_agent(
    next_step: str,
    delay: float = 0.0,
    tokens: tuple[str, ...] = ("Anything", " else?"),
    yaml_text: str = _BOOKED_YAML,
    **kwargs,
) -> PlaybookAgent:
    return PlaybookAgent(
        playbook=Playbook.from_yaml(yaml_text.replace("NEXT", next_step)),
        talker_llm=StreamLLM(list(tokens)),
        director_llm=_SlowDirector(
            {"slots": {}, "advance": "main.confirm", "note": None}, delay
        ),
        http=FakeHttp([]),
        barrier_timeout=0.05,
        **kwargs,
    )


def _agent_lines(agent: PlaybookAgent) -> list[str]:
    return [
        e.text
        for e in agent.runtime.log.events
        if isinstance(e, UtteranceEvent) and e.role == "assistant"
    ]


async def test_the_confirmation_is_spoken_before_the_goodbye() -> None:
    agent = _booked_agent("close")
    chunks = [c async for c in agent.stream_turn("yes, book it")]
    said = "All set, it is booked. Thank you, goodbye."
    assert "".join(c.text for c in chunks if c.text) == said
    assert chunks[-1].turn.text == said
    assert _agent_lines(agent) == ["All set, it is booked.", "Thank you, goodbye."]


async def test_the_confirmation_is_spoken_before_the_next_question() -> None:
    agent = _booked_agent("more")
    chunks = [c async for c in agent.stream_turn("yes, book it")]
    said = "All set, it is booked. Anything else?"
    assert "".join(c.text for c in chunks if c.text) == said
    assert chunks[-1].turn.text == said
    # The question was asked, so the next verdict has to see it.
    assert _agent_lines(agent) == ["All set, it is booked.", "Anything else?"]


async def test_a_filler_still_comes_before_the_confirmation() -> None:
    from superdialog.playbook.talker import FILLER

    agent = _booked_agent("close", delay=0.2)
    # Not a bare "yes": that one is settled without the model, so with no wait.
    spoken = await _spoken(agent, "the massage on Saturday suits me")
    assert [s.strip() for s in spoken] == [
        FILLER,
        "All set, it is booked.",
        "Thank you, goodbye.",
    ]


async def test_the_confirmation_is_not_glued_to_the_hold_line() -> None:
    from superdialog.playbook.talker import HOLD_LINE

    agent = _booked_agent("close", delay=0.3, hold_timeout=0.05, extended_timeout=5)
    spoken = "".join(await _spoken(agent, "the massage on Saturday suits me"))
    assert f"{HOLD_LINE} All set, it is booked. Thank you, goodbye." in spoken


async def test_a_reply_under_way_is_not_broken_into() -> None:
    # The opening line is still to be said when the Director settles mid-reply.
    yaml_text = _TWO_STEP_YAML.replace(
        "      - id: plans\n",
        "      - id: hello\n"
        '        goal: "Greet"\n'
        "        auto: true\n"
        '        say_verbatim: "Welcome."\n'
        "        advance_when:\n"
        '          - {when: "said", judge: llm, to: main.plans}\n'
        "      - id: plans\n",
        1,
    )
    agent = PlaybookAgent(
        playbook=Playbook.from_yaml(yaml_text),
        talker_llm=_ScriptedStreamLLM([_FRESH]),
        director_llm=_SlowDirector(_IDLE_VERDICT, 0.05),
        http=FakeHttp([]),
    )
    spoken = "".join(await _spoken(agent, "dono plan mein kya farak hai?"))
    assert "".join(_FRESH) in spoken
    assert spoken.count("Welcome.") == 1


async def test_cut_off_during_the_confirmation_the_booking_stands() -> None:
    agent = _booked_agent("more")
    stream = agent.stream_turn("yes, book it")
    assert (await stream.__anext__()).text == "All set, it is booked."
    await stream.aclose()
    assert _agent_lines(agent) == ["All set, it is booked."]  # not the question
    # The caller heard it: their next words do not undo the step.
    await _spoken(agent, "one more thing")
    assert _agent_lines(agent).count("All set, it is booked.") == 1


# -- The call moves on while the confirmation is being said --------------------


async def test_a_note_during_the_confirmation_does_not_cost_the_question() -> None:
    agent = _booked_agent("more", tokens=("Great.", " Anything", " else?"))
    spoken = []
    async for chunk in agent.stream_turn("yes, book it"):
        spoken.append(chunk.text)
        if chunk.text == "All set, it is booked.":
            agent.assist("note")
    said = "All set, it is booked. Great. Anything else?"
    assert "".join(spoken) == said
    assert chunk.turn.text == said
    assert _agent_lines(agent) == ["All set, it is booked.", "Great. Anything else?"]


async def test_a_note_before_the_first_token_does_not_cost_the_question() -> None:
    class Noted(StreamLLM):
        noted = False

        async def stream(self, messages, **kwargs):
            if not self.noted:
                self.noted = True
                agent.assist("note")
            async for token in super().stream(messages, **kwargs):
                yield token

    agent = _booked_agent("more")
    agent._talker_timer._inner = Noted(["Anything", " else?"])  # type: ignore[attr-defined]
    spoken = "".join(await _spoken(agent, "yes, book it"))
    assert spoken == "All set, it is booked. Anything else?"


async def test_a_note_during_the_confirmation_does_not_cost_the_goodbye() -> None:
    agent = _booked_agent("close")
    spoken = []
    async for chunk in agent.stream_turn("yes, book it"):
        spoken.append(chunk.text)
        if chunk.text == "All set, it is booked.":
            agent.assist("note")
    assert "".join(spoken) == "All set, it is booked. Thank you, goodbye."
    assert _agent_lines(agent) == ["All set, it is booked.", "Thank you, goodbye."]


async def test_the_line_of_a_step_the_call_has_left_is_not_spoken() -> None:
    yaml_text = _BOOKED_YAML.replace(
        '        guidance: "Ask if they need anything else."\n',
        '        say_verbatim: "Would you like a receipt?"\n',
    )
    agent = _booked_agent("more", yaml_text=yaml_text)
    spoken = []
    async for chunk in agent.stream_turn("yes, book it"):
        spoken.append(chunk.text)
        if chunk.text == "All set, it is booked.":
            await agent.runtime.redirect("main.close", "webhook")
    assert agent.runtime.state.ended
    # Whoever moved the call speaks the goodbye.
    assert "".join(spoken) == "All set, it is booked."
    assert _agent_lines(agent) == ["All set, it is booked.", "Thank you, goodbye."]


# -- A line that is said twice in one turn -------------------------------------


async def test_a_step_that_comes_back_repeats_its_line_after_the_reason() -> None:
    yaml_text = """
persona: "You are a booking assistant."
journeys:
  main:
    checkpoints:
      - id: ask
        goal: "Get the date"
        say_verbatim: "Which date?"
        advance_when:
          - {when: "caller gave a date", judge: llm, to: main.confirm}
      - id: confirm
        goal: "Say why not"
        auto: true
        say_verbatim: "Sorry, that date is full."
        advance_when:
          - {when: "said", judge: llm, to: main.ask}
"""
    agent = _booked_agent("ask", yaml_text=yaml_text)
    chunks = [c async for c in agent.stream_turn("Saturday")]
    said = "Which date? Sorry, that date is full. Which date?"
    assert "".join(c.text for c in chunks) == said
    assert chunks[-1].turn.text == said
    assert _agent_lines(agent) == [
        "Which date?",
        "Sorry, that date is full.",
        "Which date?",
    ]


async def test_a_goodbye_worded_like_an_earlier_line_still_comes_last() -> None:
    yaml_text = (
        _BOOKED_YAML.replace("All set, it is booked.", "Thank you.")
        .replace("Thank you, goodbye.", "Thank you.")
        .replace("to: main.NEXT", "to: main.booked")
        .replace(
            "      - id: more\n",
            "      - id: booked\n"
            '        goal: "Say it is booked"\n'
            "        auto: true\n"
            '        say_verbatim: "It is booked."\n'
            "        advance_when:\n"
            '          - {when: "said", judge: llm, to: main.close}\n'
            "      - id: more\n",
        )
    )
    agent = _booked_agent("close", yaml_text=yaml_text)
    chunks = [c async for c in agent.stream_turn("yes, book it")]
    said = "Thank you. It is booked. Thank you."
    assert "".join(c.text for c in chunks) == said
    assert chunks[-1].turn.text == said
    assert _agent_lines(agent) == ["Thank you.", "It is booked.", "Thank you."]


async def test_a_reply_that_begins_with_the_confirmation_does_not_repeat_it() -> None:
    # ``never_say`` holds the reply back to whole sentences, so its first chunk
    # can be the very line the runtime has logged.
    yaml_text = _BOOKED_YAML.replace(
        '        guidance: "Ask if they need anything else."\n',
        '        guidance: "Ask if they need anything else."\n'
        '        never_say: ["refund"]\n',
    )
    agent = _booked_agent(
        "more", yaml_text=yaml_text, tokens=("All set, it is booked.", " Anything else?")
    )
    chunks = [c async for c in agent.stream_turn("yes, book it")]
    said = "All set, it is booked. Anything else?"
    assert "".join(c.text for c in chunks) == said
    assert chunks[-1].turn.text == said
    assert _agent_lines(agent) == ["All set, it is booked.", "Anything else?"]


# -- Cut off in a turn of several lines ----------------------------------------

_CUT = "[interrupted by caller]"


def _heard_lines(agent: PlaybookAgent) -> list[str]:
    """What the next verdict reads as the agent's words."""
    transcript = agent.runtime.state.transcript
    return [m.text.strip() for m in transcript if m.role == "assistant"]


@pytest.mark.parametrize(
    "heard, confirmation, question",
    [
        ("All set, it", f"All set, it {_CUT}", _CUT),
        ("All set, it is book", f"All set, it is book {_CUT}", _CUT),
        ("All set, it is booked", "All set, it is booked.", _CUT),
        ("all set it is booked", "All set, it is booked.", _CUT),
        ("All set, it is booked.", "All set, it is booked.", _CUT),
        ("All set, it is booked. Any", "All set, it is booked.", f"Any {_CUT}"),
        ("All set, it is booked Any", "All set, it is booked.", f"Any {_CUT}"),
    ],
)
async def test_a_question_that_was_not_heard_was_not_asked(
    heard: str, confirmation: str, question: str
) -> None:
    agent = _booked_agent("more")
    await agent.turn("yes, book it")
    assert agent.runtime.state.spoke_from_version  # a "yes" would be to the question
    agent.mark_interrupted(heard)
    assert _heard_lines(agent) == [confirmation, question]
    assert agent.runtime.state.spoke_from_version == 0


async def test_a_question_that_was_heard_was_asked() -> None:
    agent = _booked_agent("more")
    await agent.turn("yes, book it")
    agent.mark_interrupted("All set, it is booked. Anything else?")
    assert _heard_lines(agent)[0] == "All set, it is booked."
    assert agent.runtime.state.spoke_from_version


async def test_every_line_after_the_cut_is_unheard() -> None:
    yaml_text = _BOOKED_YAML.replace("to: main.NEXT", "to: main.text").replace(
        "      - id: more\n",
        "      - id: text\n"
        '        goal: "Say what follows"\n'
        "        auto: true\n"
        '        say_verbatim: "A text is on its way."\n'
        "        advance_when:\n"
        '          - {when: "said", judge: llm, to: main.more}\n'
        "      - id: more\n",
    )
    agent = _booked_agent("more", yaml_text=yaml_text)
    await agent.turn("yes, book it")
    agent.mark_interrupted("All set,")
    assert _heard_lines(agent) == [f"All set, {_CUT}", _CUT, _CUT]


async def test_a_short_line_is_not_taken_for_the_start_of_a_longer_word() -> None:
    agent = _agent()
    for line in ("A", "Another day, then?"):
        agent.runtime.log.append(UtteranceEvent(role="assistant", text=line))
    agent.mark_interrupted("Another way")
    assert _heard_lines(agent) == ["A", f"Another way {_CUT}"]


_OPENING = "Hi, this is Lumina Spa calling about your massage booking today."


def _opening_agent() -> PlaybookAgent:
    """An agent that opens the call with a fixed line, then asks its question."""
    yaml_text = f"""
persona: "You are a booking assistant."
journeys:
  main:
    checkpoints:
      - id: hello
        goal: "Greet"
        auto: true
        say_verbatim: "{_OPENING}"
        advance_when:
          - {{when: "said", judge: llm, to: main.ask}}
      - id: ask
        goal: "Agree the booking"
        guidance: "Ask."
"""
    return PlaybookAgent(
        playbook=Playbook.from_yaml(yaml_text),
        talker_llm=StreamLLM(["Shall I", " book it?"]),
        director_llm=CannedLLM(_IDLE_VERDICT),
        http=FakeHttp([]),
    )


async def test_the_opening_line_is_not_taken_for_the_reply() -> None:
    agent = _opening_agent()
    result = await agent.turn("hello?")
    assert result.text == f"{_OPENING} Shall I book it?"
    agent.mark_interrupted("Hi, this is Lumina")
    assert _heard_lines(agent) == [f"Hi, this is Lumina {_CUT}", _CUT]
    assert agent.runtime.state.spoke_from_version == 0


async def test_cut_off_during_the_opening_line_before_any_reply() -> None:
    agent = _opening_agent()
    stream = agent.stream_turn("hello?")
    assert (await stream.__anext__()).text == _OPENING
    await stream.aclose()
    agent.mark_interrupted("Hi, this is Lumina")
    assert _heard_lines(agent) == [f"Hi, this is Lumina {_CUT}"]


async def test_the_opening_line_of_an_earlier_turn_is_left_alone() -> None:
    agent = _opening_agent()
    await agent.turn("hello?")
    await agent.turn("who is this?")
    agent.mark_interrupted("Shall")
    assert _heard_lines(agent) == [_OPENING, "Shall I book it?", f"Shall {_CUT}"]


async def test_a_line_said_outside_a_turn_leaves_the_opening_line_alone() -> None:
    agent = _opening_agent()
    await agent.turn("hello?")
    # Logged by the host, with no reply to it: nothing of this turn to correct.
    agent.runtime.log.append(UtteranceEvent(role="user", text="hello again"))
    agent.mark_interrupted("One mo")
    assert _heard_lines(agent) == [_OPENING, "Shall I book it?"]
