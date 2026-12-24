"""ToolSpec.requires: a risky tool is gated on ITS OWN details, whichever step runs it.

Regression: the interception guard read required slots off the step that runs
the tool. A booking step usually declares none (the previous step collected
them), so the guard had nothing to check and the POST went out unconfirmed.
"""

import json
import logging
import textwrap
import time

import anyio
import pytest

from superdialog.playbook.agent import PlaybookAgent
from superdialog.playbook.events import (
    AdvanceEvent,
    DegradedEvent,
    ExternalEvent,
    RevertEvent,
    SlotWriteEvent,
    SpeechCorrectionEvent,
    SteeringNoteEvent,
    ToolCallEvent,
    UtteranceEvent,
)
from superdialog.playbook.holds import agrees
from superdialog.playbook.models import Playbook
from superdialog.playbook.render import render_view
from superdialog.playbook.runtime import PlaybookRuntime
from superdialog.playbook.talker import RECOVERY_LINE, Talker
from tests.playbook.test_intercept import _AllowLLM
from tests.playbook.test_replay import SequencedLLM
from tests.playbook.test_toolexec import FakeHttp

_IDLE = {"slots": {}, "advance": None, "note": None}


def _swap(yaml: str, old: str, new: str) -> str:
    """Replace once; a fixture edit that matches nothing must fail."""
    assert old in yaml, old
    return yaml.replace(old, new, 1)


YAML = textwrap.dedent("""
    journeys:
      b:
        checkpoints:
          - id: collect
            goal: "Get name and date"
            slots:
              name: {type: str, required: true}
              date: {type: date, required: true}
            advance_when:
              - {when: "agrees", judge: llm, to: b.confirm, requires: [name, date]}
          - id: confirm
            goal: "Book it"
            on_failure: b.unbooked
            gate: hard
            pipeline: book
            say_verbatim: "Booked for {{ slots.name }}."
            advance_when:
              - {when: "pipeline.ok", judge: expr, to: b.close}
          - id: close
            say_verbatim: "Goodbye."
            terminal: true
            outcome: booked
          - id: unbooked
            terminal: true
    tools:
      - id: create_booking
        method: POST
        url: "https://api.test/book"
        body: {name: "{{ slots.name }}", date: "{{ slots.date }}"}
        store_response_as: booking
        tier: irreversible
        requires: [name, date]
    pipelines:
      - {id: book, steps: [{tool: create_booking}]}
    handlers:
      - {id: paid, on: webhook.paid, pipeline: book}
""")

ON_ENTER_YAML = YAML.replace(
    "pipeline: book\n", "on_enter: [create_booking]\n", 1
).replace('"pipeline.ok"', '"results.booking.ok"')
COMPENSABLE_YAML = YAML.replace("tier: irreversible", "tier: compensable")


def _bare(yaml: str) -> str:
    """The booking as a risky tool that lists no details to check."""
    out = yaml.replace("tier: irreversible", "tier: compensable")
    return _swap(out, "    requires: [name, date]\n", "")


def _hear(rt: PlaybookRuntime, text: str) -> None:
    rt.log.append(UtteranceEvent(role="user", text=text))




def _rt(
    yaml: str = YAML, verdicts=(), http=None, **kw
) -> tuple[PlaybookRuntime, FakeHttp]:
    http = http or FakeHttp([(200, {"id": "x"})])
    kw.setdefault("intercept_llm", _AllowLLM(allow=True))
    rt = PlaybookRuntime(
        Playbook.from_yaml(yaml),
        director_llm=SequencedLLM(list(verdicts) or [_IDLE]),
        http=http,
        **kw,
    )
    return rt, http


def _write(
    rt: PlaybookRuntime, key: str, value: str, status: str = "confirmed"
) -> None:
    rt.log.append(SlotWriteEvent(key=key, value=value, status=status, by="director"))


def _speak(rt: PlaybookRuntime, text: str, version: int | None = None) -> None:
    """The Talker's line, as the agent logs it."""
    rt.log.append(
        UtteranceEvent(
            role="assistant",
            text=text,
            spoke_from_version=rt.state.version if version is None else version,
        )
    )


def _runs(rt: PlaybookRuntime) -> list[str]:
    return [e.tool for e in rt.log.events if isinstance(e, ToolCallEvent)]


async def _blocked_on_date(yaml: str = YAML, verdicts=(), **kw):
    """In the booking step with the date heard but not confirmed."""
    rt, http = _rt(yaml, verdicts, **kw)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", "provisional")
    await rt.redirect("b.confirm", "skipped ahead")
    assert http.calls == []
    return rt, http


# -- nothing is sent until the tool's own details are settled ---------------


@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML, COMPENSABLE_YAML])
@pytest.mark.parametrize("date_status", [None, "provisional"])
async def test_unsettled_details_hold_the_tool_and_ask(
    yaml: str, date_status: str | None
) -> None:
    rt, http = _rt(yaml)
    await rt.start()
    _write(rt, "name", "Asha")
    if date_status:
        _write(rt, "date", "2027-01-05", date_status)
    # Jumped into the booking step past its `requires` (budget / supervisor).
    await rt.redirect("b.confirm", "skipped ahead")
    assert http.calls == []
    assert rt.state.checkpoint_id == "b.confirm"
    assert "date" in (rt.state.steering_note or "")
    assert "name" not in (rt.state.steering_note or "")


@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML, COMPENSABLE_YAML])
async def test_confirmed_details_send_once(yaml: str) -> None:
    rt, http = _rt(yaml)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    said = await rt.redirect("b.confirm", "ready")
    assert len(http.calls) == 1
    assert rt.state.checkpoint_id == "b.close"
    assert "Booked for Asha." in said


async def test_provisional_soft_slot_ok_for_compensable_not_irreversible() -> None:
    for yaml, sent in ((COMPENSABLE_YAML, 1), (YAML, 0)):
        rt, http = _rt(yaml)
        await rt.start()
        _write(rt, "name", "Asha", "provisional")
        _write(rt, "date", "2027-01-05")
        await rt.redirect("b.confirm", "go")
        assert len(http.calls) == sent


# -- recovery: the caller is asked, then the action goes through ------------


async def test_yes_to_the_readback_confirms_then_books_and_says_so() -> None:
    rt, http = await _blocked_on_date()
    _speak(rt, "That's 5 January, right?")
    said = await rt.on_user_text("yes")
    assert len(http.calls) == 1
    assert rt.state.outcome == "booked"
    assert "Booked for Asha." in said


@pytest.mark.parametrize("yaml", [YAML, COMPENSABLE_YAML])
async def test_yes_to_something_else_confirms_nothing(yaml: str) -> None:
    """The block landed after the Talker spoke, or only a silence prompt did."""
    rt, http = _rt(yaml)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", "provisional")
    before = rt.state.version
    await rt.redirect("b.confirm", "skipped ahead")
    _speak(rt, "Shall I text you directions?", before)
    rt.log.append(UtteranceEvent(role="assistant", text="Are you still there?"))
    await rt.on_user_text("yes")
    assert http.calls == []
    assert rt.state.slots["date"].status == "provisional"


async def test_correction_while_blocked_is_heard_not_overridden_by_yes() -> None:
    """An already-true expr rule must not skip the Director while blocked."""
    yaml = _swap(YAML, '"pipeline.ok"', '"slots.date is not None"')
    fix = {
        "slots": {"date": "2027-01-06"},
        "spans": {"date": "2027-01-06"},
        "advance": None,
        "note": None,
    }
    rt, http = await _blocked_on_date(yaml, [fix, _IDLE])
    _speak(rt, "That's 5 January, right?")
    await rt.on_user_text("no, 2027-01-06")
    assert http.calls == []
    assert rt.state.checkpoint_id == "b.confirm"
    _speak(rt, "The 6th then?")
    await rt.on_user_text("yes")
    assert [c["body"]["date"] for c in http.calls] == ["2027-01-06"]


async def test_missing_detail_can_be_given_on_the_blocked_step() -> None:
    """The Director is told about slots this step does not declare itself."""
    given = {"slots": {"date": "2027-01-05"}, "advance": None, "note": None}
    prompts: list[str] = []

    class Recording(SequencedLLM):
        async def complete(self, messages, **kwargs):
            prompts.append(messages[0]["content"])
            return await super().complete(messages, **kwargs)

    http = FakeHttp([(200, {})])
    rt = PlaybookRuntime(
        Playbook.from_yaml(YAML),
        director_llm=Recording([given, _IDLE]),
        http=http,
        intercept_llm=_AllowLLM(allow=True),
    )
    await rt.start()
    _write(rt, "name", "Asha")
    await rt.redirect("b.confirm", "skipped ahead")
    await rt.on_user_text("2027-01-05")
    assert "- date (date" in prompts[0]
    assert http.calls == []
    _speak(rt, "5 January?")
    await rt.on_user_text("yes")
    assert len(http.calls) == 1


async def test_answer_that_settles_the_detail_does_not_skip_the_tool() -> None:
    """ "yes" confirms AND matches the step's exit rule: the tool still runs."""
    yaml = _swap(
        ON_ENTER_YAML,
        '{when: "results.booking.ok", judge: expr, to: b.close}',
        '{when: "caller is happy", judge: llm, to: b.close}',
    )
    leave = {"slots": {}, "advance": "b.close", "note": None}
    rt, http = await _blocked_on_date(yaml, [leave])
    _speak(rt, "That's 5 January, right?")
    await rt.on_user_text("yes")
    assert len(http.calls) == 1


async def test_siblings_run_once_after_a_block() -> None:
    """Nothing on the step runs until everything on it can."""
    yaml = _swap(ON_ENTER_YAML, "[create_booking]", "[sms, create_booking]")
    yaml = _swap(
        yaml,
        "pipelines:\n",
        "  - {id: sms, method: POST, url: 'https://api.test/sms'}\npipelines:\n",
    )
    rt, http = await _blocked_on_date(
        yaml, [_IDLE], http=FakeHttp([(200, {}), (200, {})])
    )
    await rt.on_user_text("hmm")
    assert http.calls == []
    _speak(rt, "That's 5 January, right?")
    await rt.on_user_text("yes")
    assert _runs(rt) == ["sms", "create_booking"]


async def test_turn_budget_still_ends_a_blocked_step() -> None:
    yaml = _swap(
        YAML,
        "        pipeline: book\n",
        "        pipeline: book\n        turn_budget: 1\n        on_failure: b.close\n",
    )
    rt, http = await _blocked_on_date(yaml, [_IDLE])
    for _ in range(4):
        assert not rt.state.ended
        await rt.on_user_text("hmm")
    assert rt.state.ended and http.calls == []


TERMINAL_YAML = _swap(
    ON_ENTER_YAML,
    "        advance_when:\n"
    '          - {when: "results.booking.ok", judge: expr, to: b.close}\n',
    "        terminal: true\n        outcome: booked\n",
)


async def test_terminal_step_waits_for_its_tool() -> None:
    rt, http = await _blocked_on_date(TERMINAL_YAML)
    assert not rt.state.ended and rt.state.outcome is None
    _speak(rt, "That's 5 January, right?")
    said = await rt.on_user_text("yes")
    assert len(http.calls) == 1
    assert said == ["Booked for Asha."]
    assert rt.state.outcome == "booked"


@pytest.mark.parametrize("how", ["silence", "goodbye"])
async def test_leaving_caller_is_let_go_and_the_unsent_tool_logged(how: str) -> None:
    yaml = TERMINAL_YAML + textwrap.dedent("""
        interrupts:
          - {id: goodbye, when: "says goodbye", to: b.confirm}
        policies:
          silence: {max_prompts: 0, then: b.confirm}
    """)
    rt, http = _rt(yaml)
    await rt.start()
    if how == "silence":
        await rt.on_external(ExternalEvent(kind="silence", name="user_silence"))
    else:
        await rt._advance("b.confirm", "interrupt:goodbye", [])
        await rt._quiesce()
    assert rt.state.ended and http.calls == []
    assert rt.state.outcome is None  # "booked" would be a lie
    assert not any("Booked" in m.text for m in rt.state.transcript)
    assert _logged_unsent(rt)


async def test_detour_stays_until_its_tool_has_run() -> None:
    yaml = YAML + textwrap.dedent("""
        interrupts:
          - {id: cancel, when: "cancel it", to: x.cancel, resume: true}
    """)
    yaml = _swap(
        yaml,
        "tools:\n",
        "  x:\n    checkpoints:\n"
        "      - {id: cancel, on_enter: [create_booking], on_failure: b.unbooked}\n"
        "tools:\n",
    )
    go = {"slots": {}, "advance": None, "interrupt": "cancel", "note": None}
    rt, http = _rt(yaml, [go, _IDLE, _IDLE])
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", "provisional")
    await rt.on_user_text("cancel my old one")
    assert rt.state.checkpoint_id == "x.cancel" and http.calls == []
    _speak(rt, "The one on 5 January?")
    await rt.on_user_text("yes")
    assert len(http.calls) == 1
    assert rt.state.checkpoint_id == "x.cancel"  # the caller hears the result
    await rt.on_user_text("thanks")
    assert rt.state.checkpoint_id == "b.collect"


async def test_same_key_for_two_people_is_named_and_confirmed() -> None:
    yaml = textwrap.dedent("""
        multi_entity: true
        journeys:
          k:
            checkpoints:
              - {id: own, slots: {dob: {type: date}}}
              - {id: partner, entity: partner, slots: {dob: {type: date}}}
              - {id: submit, on_enter: [file], on_failure: k.sorry}
              - {id: sorry}
        tools:
          - id: file
            method: POST
            url: "https://api.test/file"
            tier: irreversible
            requires: [dob, "partner:dob"]
    """)
    rt, http = _rt(yaml)
    await rt.start()
    for entity in ("caller", "partner"):
        rt.log.append(
            SlotWriteEvent(
                key="dob",
                value="1990-01-01",
                status="provisional",
                by="director",
                entity=entity,
            )
        )
    await rt.redirect("k.submit", "go")
    assert "confirmation of: dob, partner:dob" in (rt.state.steering_note or "")
    _speak(rt, "Both 1 January 1990?")
    await rt.on_user_text("yes")
    assert len(http.calls) == 1


async def test_cleared_slot_counts_as_missing() -> None:
    rt, http = _rt()
    await rt.start()
    _write(rt, "name", "Asha")
    rt.log.append(
        SlotWriteEvent(key="date", value=None, status="confirmed", by="director")
    )
    await rt.redirect("b.confirm", "go")
    assert http.calls == []
    assert "still need: date" in (rt.state.steering_note or "")


@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
async def test_detail_lost_during_the_model_check_blocks(yaml: str) -> None:
    class Racing(_AllowLLM):
        async def complete(self, messages, **kwargs):
            _write(rt, "date", "", "confirmed")
            rt.log.append(
                SlotWriteEvent(
                    key="date", value=None, status="confirmed", by="director"
                )
            )
            return await super().complete(messages, **kwargs)

    rt, http = _rt(yaml, intercept_llm=Racing(allow=True))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.calls == []


async def test_agent_reads_back_after_a_late_block_then_books() -> None:
    """Through the real agent: the block lands after the Talker has spoken."""

    class Talk:
        async def stream(self, messages, **kwargs):
            held = "still need confirmation of: date" in messages[0]["content"]
            yield "Is 5 January right?" if held else "Shall I text you directions?"

    http = FakeHttp([(200, {})])
    agent = PlaybookAgent(
        Playbook.from_yaml(YAML),
        talker_llm=Talk(),
        director_llm=SequencedLLM([_IDLE]),
        intercept_llm=_AllowLLM(allow=True),
        http=http,
        settle_before_speak=True,
    )
    await agent.runtime.start()
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05", "provisional")
    await agent.turn("do you have parking")
    await agent.runtime.redirect("b.confirm", "supervisor")
    asked = await agent.turn("yes")  # to the directions, not to the date
    assert http.calls == [] and asked.text == "Is 5 January right?"
    done = await agent.turn("yes")
    assert len(http.calls) == 1
    assert "Booked for Asha." in done.text
    assert agent.runtime.state.outcome == "booked"


async def test_agent_reports_a_held_terminal_line_once() -> None:
    class Talk:
        async def stream(self, messages, **kwargs):
            yield "Is 5 January right?"

    agent = PlaybookAgent(
        Playbook.from_yaml(TERMINAL_YAML),
        talker_llm=Talk(),
        director_llm=SequencedLLM([_IDLE]),
        intercept_llm=_AllowLLM(allow=True),
        http=FakeHttp([(200, {})]),
    )
    await agent.runtime.start()
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05", "provisional")
    await agent.runtime.redirect("b.confirm", "supervisor")
    await agent.turn("hello")
    done = await agent.turn("yes")
    assert done.text == "Booked for Asha."
    said = [m.text for m in agent.runtime.state.transcript]
    assert said.count("Booked for Asha.") == 1


# -- the hold does not depend on the live steering note ----------------------


_NAME = {
    "slots": {"name": "Asha"},
    "spans": {"name": "Asha"},
    "advance": None,
    "note": None,
}


async def test_other_notes_do_not_end_the_hold() -> None:
    """Supervisor and repair notes replace the hold's own note."""

    class Talk:
        async def stream(self, messages, **kwargs):
            assert "still need confirmation of: date" in messages[0]["content"]
            yield "Is that 5 January?"

    rt, http = await _blocked_on_date(TERMINAL_YAML)
    rt.log.append(SteeringNoteEvent(text="Stop re-asking.", kind="repair"))
    said = "".join([c.text async for c in Talker(rt._pb, Talk()).speak(rt.state)])
    assert said == "Is that 5 January?"
    _speak(rt, said)
    assert await rt.on_user_text("yes") == ["Booked for Asha."]
    assert len(http.calls) == 1


async def test_a_note_every_turn_does_not_cost_the_yes() -> None:
    rt, http = await _blocked_on_date(YAML, [{**_IDLE, "note": "be kind"}])
    _speak(rt, "That's 5 January, right?")
    await rt.on_user_text("hmm")
    assert rt.state.steering_note is not None
    _speak(rt, "5 January, right?")
    await rt.on_user_text("yes")
    assert len(http.calls) == 1


# -- what counts as a yes ----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["Yes, that's right.", "correct", "haan ji", "हाँ जी", "ठीक है", "जी हाँ।"]
    + ["yes it is", "yes, thank you", "Yes please, go ahead and book it", "confirmed"]
    + ["yes sir", "I confirm", "absolutely", "haan kar dijiye", "jee haan"]
    + ["हाँ, कर दीजिए", "जी हाँ, बुक कर दीजिए", "हाँ बिलकुल", "ji haan, book kar do"],
)
def test_plain_agreement(text: str) -> None:
    assert agrees(text)


@pytest.mark.parametrize(
    "text",
    ["", "yes, make it the 6th", "no", "not right", "yes but wait", "yesterday"]
    + ["okay, and", "yes and"]
    + ["right?", "ha ha", "it's fine", "जी?", "thank you", "and", "yes and a taxi"],
)
def test_not_plain_agreement(text: str) -> None:
    assert not agrees(text)


async def test_yes_does_not_confirm_a_value_the_agent_had_not_seen() -> None:
    rt, http = await _blocked_on_date()
    seen = rt.state.version
    _write(rt, "date", "2027-01-06", "provisional")
    _speak(rt, "Oh, sorry about that?", seen)  # rendered before the correction
    await rt.on_user_text("yes")
    assert http.calls == []


async def test_yes_does_not_confirm_while_something_is_missing() -> None:
    """ "sure" answers "may I have your name?", not the date."""
    rt, http = _rt()
    await rt.start()
    _write(rt, "date", "2027-01-05", "provisional")
    await rt.redirect("b.confirm", "skipped ahead")
    _speak(rt, "May I have your name?")
    await rt.on_user_text("sure")
    assert rt.state.slots["date"].status == "provisional" and http.calls == []


async def test_yes_does_not_confirm_a_question_that_was_cut_off() -> None:
    rt, http = await _blocked_on_date()
    _speak(rt, "Okay, so that's 5 January, right?")
    rt.log.append(
        SpeechCorrectionEvent(utterance_version=rt.log.version, heard_text="Okay,")
    )
    await rt.on_user_text("yes")
    assert http.calls == []


@pytest.mark.parametrize("gate", ["gate: soft", "gate: hard"])
async def test_detail_given_on_the_held_step_is_read_back(gate: str) -> None:
    """Misheard once is enough to send it wrong, whatever the step's own gate."""
    rt, http = _rt(_swap(YAML, "gate: hard", gate), [_NAME, _IDLE])
    await rt.start()
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "skipped ahead")
    await rt.on_user_text("Asha")
    assert http.calls == []
    _speak(rt, "Asha, right?")
    await rt.on_user_text("yes")
    assert len(http.calls) == 1


# -- leaving a held step -----------------------------------------------------


DECLINE_YAML = _swap(
    _swap(
        YAML,
        '          - {when: "pipeline.ok", judge: expr, to: b.close}\n',
        '          - {when: "pipeline.ok", judge: expr, to: b.close}\n'
        '          - {when: "no longer wants it", judge: llm, to: b.declined}\n',
    ),
    "tools:\n",
    "      - {id: declined, terminal: true, outcome: declined}\ntools:\n",
)
_DECLINE = {**_IDLE, "advance": "b.declined"}


def _logged_unsent(rt: PlaybookRuntime) -> bool:
    return any(
        isinstance(e, DegradedEvent) and "create_booking not sent" in e.detail
        for e in rt.log.events
    )


async def test_caller_can_decline_a_held_step() -> None:
    rt, http = await _blocked_on_date(DECLINE_YAML, [_DECLINE])
    _speak(rt, "That's 5 January, right?")
    await rt.on_user_text("actually leave it")
    assert rt.state.outcome == "declined" and http.calls == []
    assert _logged_unsent(rt)
    assert "NOT done" in (rt.state.steering_note or "")


@pytest.mark.parametrize("name_gate", ["", ", gate: soft"])
async def test_detail_and_refusal_in_one_breath_sends_nothing(name_gate: str) -> None:
    yaml = _swap(
        DECLINE_YAML,
        "name: {type: str, required: true}",
        f"name: {{type: str, required: true{name_gate}}}",
    )
    verdict = {**_NAME, "advance": "b.declined"}
    rt, http = _rt(yaml, [verdict])
    await rt.start()
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "skipped ahead")
    await rt.on_user_text("It's Asha, but don't book it after all")
    assert rt.state.outcome == "declined" and http.calls == []


async def test_goodbye_ends_a_held_step_at_once() -> None:
    """The one-question wrap guard has been spent: the caller was just asked."""
    yaml = DECLINE_YAML + textwrap.dedent("""
        interrupts:
          - {id: goodbye, when: "says goodbye", to: b.declined}
    """)
    rt, http = _rt(yaml)
    await rt.start()
    _write(rt, "name", "Asha")
    await rt.redirect("b.confirm", "skipped ahead")
    await rt.on_user_text("goodbye")
    assert rt.state.outcome == "declined" and http.calls == []


async def test_goodbye_to_the_held_terminal_step_itself_ends_the_call() -> None:
    yaml = TERMINAL_YAML + textwrap.dedent("""
        interrupts:
          - {id: goodbye, when: "says goodbye", to: b.confirm}
    """)
    rt, http = await _blocked_on_date(yaml)
    assert await rt.on_user_text("goodbye") == []
    assert rt.state.ended and http.calls == []
    assert rt.state.outcome is None and _logged_unsent(rt)


async def test_camping_detour_returns_when_its_budget_is_spent() -> None:
    yaml = YAML + textwrap.dedent("""
        interrupts:
          - {id: cancel, when: "cancel it", to: x.cancel, resume: true}
    """)
    yaml = _swap(
        yaml,
        "tools:\n",
        "  x:\n    checkpoints:\n"
        "      - {id: cancel, on_enter: [create_booking], turn_budget: 1}\ntools:\n",
    ).replace("tier: irreversible", "tier: compensable")  # needs no on_failure
    rt, http = _rt(yaml, [{**_IDLE, "interrupt": "cancel"}, _IDLE])
    await rt.start()
    for text in ("cancel my old one", "never mind", "hello", "um", "for Friday"):
        await rt.on_user_text(text)
    assert rt.state.checkpoint_id == "b.collect" and http.calls == []


# -- a sibling tool fails, a check refuses, a webhook lands ------------------


_HOLD_TOOL = (
    "tools:\n  - {id: hold, method: POST, url: 'https://api.test/hold', "
    "store_response_as: hold, slot_updates: {hold_id: id}}\n"
)


async def test_failed_sibling_takes_its_own_route() -> None:
    """The caller cannot supply a hold id: let the step's rules run."""
    yaml = _swap(ON_ENTER_YAML, "[create_booking]", "[hold, create_booking]")
    yaml = _swap(
        yaml, "requires: [name, date]\npipelines", "requires: [hold_id]\npipelines"
    )
    yaml = _swap(yaml, "tools:\n", _HOLD_TOOL)
    yaml = _swap(
        yaml,
        '{when: "results.booking.ok", judge: expr, to: b.close}',
        '{when: "not results.hold.ok", judge: expr, to: b.collect}',
    )
    rt, _ = _rt(yaml, http=FakeHttp([(409, {})]))
    await rt.start()
    said = await rt.redirect("b.confirm", "go")
    assert rt.state.checkpoint_id == "b.collect"
    assert _runs(rt) == ["hold"] and said == []


async def test_terminal_step_never_claims_what_a_failed_sibling_prevented() -> None:
    yaml = _swap(TERMINAL_YAML, "[create_booking]", "[hold, create_booking]")
    yaml = _swap(
        yaml, "requires: [name, date]\npipelines", "requires: [hold_id]\npipelines"
    )
    yaml = _swap(yaml, "tools:\n", _HOLD_TOOL)
    rt, _ = _rt(yaml, http=FakeHttp([(500, {})]))
    await rt.start()
    said = await rt.redirect("b.confirm", "go")
    assert rt.state.ended and rt.state.outcome is None
    assert said == [] and _logged_unsent(rt)


@pytest.mark.parametrize("yaml", [YAML, TERMINAL_YAML])
async def test_refused_tool_keeps_the_step_open(yaml: str) -> None:
    rt, http = _rt(yaml, intercept_llm=_AllowLLM(allow=False))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    said = await rt.redirect("b.confirm", "go")
    assert http.calls == [] and said == []
    assert rt.state.checkpoint_id == "b.confirm" and not rt.state.ended


@pytest.mark.parametrize("yaml", [YAML, TERMINAL_YAML])
async def test_webhook_during_the_request_does_not_send_it_again(yaml: str) -> None:
    yaml = _swap(
        yaml, "requires: [name, date]\npipelines", "requires: [name]\npipelines"
    )
    yaml = _swap(
        yaml, "tools:\n", "tools:\n  - {id: note, url: 'https://api.test/n'}\n"
    )
    yaml = _swap(yaml, "handlers:\n", "  - {id: n, steps: [{tool: note}]}\nhandlers:\n")
    yaml = _swap(
        yaml, "on: webhook.paid, pipeline: book", "on: webhook.paid, pipeline: n"
    )
    sent: list[str] = []

    async def http(*, url: str, **kwargs):
        sent.append(url.rsplit("/", 1)[1])
        if sent[-1] == "book":
            await rt.on_external(ExternalEvent(kind="webhook", name="paid", payload={}))
            assert not rt.state.ended
        return 200, {}

    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    said = await rt.redirect("b.confirm", "go")
    assert sent == ["book", "n"]
    assert "Booked for Asha." in said and rt.state.outcome == "booked"


async def test_denial_without_requires_keeps_its_script_and_its_note() -> None:
    """The step's own question is how the caller gets to settle it."""
    yaml = _bare(ON_ENTER_YAML)
    yaml = _swap(yaml, "[create_booking]\n", "[create_booking]\n        pipeline: n\n")
    yaml = _swap(
        yaml,
        "gate: hard",
        "gate: hard\n        slots: {card: {type: str, required: true}}",
    )
    yaml = _swap(
        yaml, "tools:\n", "tools:\n  - {id: note, url: 'https://api.test/n'}\n"
    )
    yaml = _swap(yaml, "handlers:\n", "  - {id: n, steps: [{tool: note}]}\nhandlers:\n")
    rt, _ = _rt(yaml)
    await rt.start()
    _write(rt, "name", "Asha")
    await rt.redirect("b.confirm", "go")
    assert _runs(rt) == ["note"]
    assert "create_booking" in (rt.state.steering_note or "")
    said = "".join([c.text async for c in Talker(rt._pb, None).speak(rt.state)])
    assert said == "Booked for Asha."


# -- what the caller hears --------------------------------------------------


@pytest.mark.parametrize("strict", [False, True])
async def test_blocked_step_never_speaks_its_success_line(strict: bool) -> None:
    class Talk:
        async def stream(self, messages, **kwargs):
            assert "still need confirmation of: date" in messages[0]["content"]
            yield "Is that 5 January?"

    # A strict step may not run an irreversible tool at all.
    yaml = _swap(
        COMPENSABLE_YAML if strict else YAML,
        "gate: hard",
        f"gate: hard\n        strict: {strict}",
    )
    rt, _ = await _blocked_on_date(yaml)
    said = "".join([c.text async for c in Talker(rt._pb, Talk()).speak(rt.state)])
    assert "Booked" not in said
    assert said == (RECOVERY_LINE if strict else "Is that 5 January?")
    _speak(rt, said)
    await rt.on_user_text("yes")
    # A strict step cannot read anything back, so "yes" confirms nothing.
    assert rt.state.slots["date"].status == ("provisional" if strict else "confirmed")


async def test_detail_nobody_collects_blocks_in_place() -> None:
    """A tool-set key has no collecting step: do not ask the caller for it."""
    yaml = YAML.replace(
        "requires: [name, date]\npipelines", "requires: [hold_id]\npipelines"
    )
    yaml = yaml.replace(
        "pipelines:\n",
        "  - {id: hold, url: 'https://api.test/h', slot_updates: {hold_id: id}}\n"
        "pipelines:\n",
        1,
    )
    rt, http = _rt(yaml)
    await rt.start()
    await rt.redirect("b.confirm", "go")
    assert http.calls == []
    assert rt.state.checkpoint_id == "b.confirm"
    assert "create_booking" in (rt.state.steering_note or "")
    assert "hold_id" not in (rt.state.steering_note or "")


async def test_on_enter_tool_skipped_by_when_is_not_chased() -> None:
    yaml = _swap(
        ON_ENTER_YAML,
        "tier: irreversible",
        'tier: irreversible\n    when: "slots.wants_it"',
    )
    rt, http = _rt(yaml)
    await rt.start()
    await rt.redirect("b.confirm", "go")
    assert http.calls == []
    assert rt.state.checkpoint_id == "b.confirm"
    assert rt.state.steering_note is None


# -- webhook handlers -------------------------------------------------------


async def test_handler_pipeline_is_gated_too() -> None:
    rt, http = _rt()
    await rt.start()
    paid = ExternalEvent(kind="webhook", name="paid", payload={})
    await rt.on_external(paid)
    assert http.calls == []
    assert any(
        isinstance(e, DegradedEvent) and "create_booking" in e.detail
        for e in rt.log.events
    )
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(paid)
    assert len(http.calls) == 1


# -- the model check ------------------------------------------------------


async def test_missing_details_block_without_spending_a_model_call() -> None:
    guard = _AllowLLM(allow=True)
    rt, http = _rt(intercept_llm=guard)
    await rt.start()
    await rt.redirect("b.confirm", "go")
    assert http.calls == [] and guard.calls == []


# -- load-time checks -------------------------------------------------------


def test_unknown_requires_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="dtae"):
        Playbook.from_yaml(
            YAML.replace(
                "requires: [name, date]\npipelines", "requires: [name, dtae]\npipelines"
            )
        )


@pytest.mark.parametrize("tier", ["tier: reversible", ""])
def test_requires_without_a_risky_tier_is_rejected(tier: str) -> None:
    """The gate only runs for risky tiers; a silent no-op would look protected."""
    with pytest.raises(ValueError, match="tier"):
        Playbook.from_yaml(YAML.replace("tier: irreversible", tier))


def test_risky_tool_with_nothing_to_check_warns(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        Playbook.from_yaml(_bare(YAML))
    assert "create_booking" in caplog.text and "requires" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        Playbook.from_yaml(YAML)
    assert "list the details it needs" not in caplog.text


def test_key_an_earlier_step_also_sets_is_accepted() -> None:
    yaml = _swap(
        YAML, "requires: [name, date]\npipelines", "requires: [hold_id]\npipelines"
    )
    yaml = _swap(yaml, "steps: [{tool", "steps: [{tool: hold}, {tool")
    yaml = _swap(yaml, "tools:\n", _HOLD_TOOL)
    yaml = _swap(
        yaml,
        "          - id: collect\n".removeprefix("    "),
        "      - id: collect\n        on_enter: [hold]\n",
    )
    Playbook.from_yaml(yaml)


def test_key_only_set_inside_the_same_pipeline_is_rejected() -> None:
    """Slot writes land when the pipeline ends, so the gate could never open."""
    yaml = YAML.replace(
        "requires: [name, date]\npipelines", "requires: [hold_id]\npipelines"
    ).replace("steps: [{tool", "steps: [{tool: hold}, {tool")
    yaml = yaml.replace(
        "pipelines:\n",
        "  - {id: hold, url: 'https://api.test/h', slot_updates: {hold_id: id}}\n"
        "pipelines:\n",
        1,
    )
    with pytest.raises(ValueError, match="env_updates"):
        Playbook.from_yaml(yaml)


# -- the shipped example ----------------------------------------------------


@pytest.mark.parametrize("status", [None, "provisional"])
async def test_example_booking_is_not_sent_unconfirmed(status: str | None) -> None:
    http = FakeHttp([(200, {})])
    rt = PlaybookRuntime(
        Playbook.load("examples/playbooks/booking.yaml"),
        director_llm=SequencedLLM([_IDLE]),
        intercept_llm=_AllowLLM(allow=True),
        http=http,
    )
    await rt.start()
    if status:
        for k, v in (("name", "Asha"), ("service", "massage"), ("date", "2027-01-05")):
            _write(rt, k, v, status)
    await rt.redirect("booking.confirm", "skipped ahead")
    assert http.calls == []
    assert rt.state.outcome is None


# -- races and unseen corrections -------------------------------------------


async def test_step_left_during_a_request_runs_no_more_of_its_tools() -> None:
    yaml = _swap(ON_ENTER_YAML, "[create_booking]", "[first, create_booking]")
    yaml = _swap(
        yaml, "tools:\n", "tools:\n  - {id: first, url: 'https://api.test/first'}\n"
    )
    sent: list[str] = []

    async def http(*, url: str, **kwargs):
        sent.append(url.rsplit("/", 1)[1])
        if sent[-1] == "first":  # a webhook moves the call meanwhile
            await rt.redirect("b.collect", "caller changed course")
        return 200, {}

    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert sent == ["first"] and rt.state.checkpoint_id == "b.collect"


async def test_yes_does_not_wave_through_a_correction_nobody_mentioned() -> None:
    rt, http = await _blocked_on_date()
    _speak(rt, "That's 5 January, right?")
    note = "They asked for the 6th, not the 5th."
    rt.log.append(SteeringNoteEvent(text=note, kind="repair"))
    await rt.on_user_text("yes")
    assert http.calls == []


async def test_hold_does_not_erase_a_correction_before_the_talker_sees_it() -> None:
    rt, _ = await _blocked_on_date()
    note = "They asked for the 6th, not the 5th."
    rt.log.append(SteeringNoteEvent(text=note, kind="repair"))
    await rt.on_user_text("hello?")
    prompt = render_view(rt._pb, rt.state).messages[0]["content"]
    assert note in prompt and "still need confirmation of: date" in prompt


async def test_webhook_does_not_send_what_the_step_is_sending() -> None:
    calls: list[str] = []

    async def http(*, url: str, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            await rt.on_external(ExternalEvent(kind="webhook", name="paid", payload={}))
        return 200, {}

    rt, _ = _rt(YAML, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert len(calls) == 1 and rt.state.outcome == "booked"


async def test_yes_after_an_aborted_line_confirms_nothing() -> None:
    """Barge-in without a host correction: only the words so far were logged."""

    class Talk:
        async def stream(self, messages, **kwargs):
            yield "Okay?"
            yield " So, 5 January, right?"

    http = FakeHttp([(200, {})])
    agent = PlaybookAgent(
        Playbook.from_yaml(YAML),
        talker_llm=Talk(),
        director_llm=SequencedLLM([_IDLE]),
        intercept_llm=_AllowLLM(allow=True),
        http=http,
    )
    await agent.runtime.start()
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05", "provisional")
    await agent.runtime.redirect("b.confirm", "supervisor")
    stream = agent.stream_turn("hello")
    assert (await anext(stream)).text == "Okay?"
    await stream.aclose()
    assert agent.runtime.state.steering_kind == "steer"  # not taken for a re-ask
    await agent.turn("yes")
    assert http.calls == []


# -- a call that moves, or a caller who talks, while something is in flight ---


class _SlowHttp:
    """Each request takes ``delay``; ``during`` runs once, inside the first."""

    def __init__(self, delay: float = 0.0, during=None) -> None:
        self.sent: list[str] = []
        self.delay, self.during = delay, during

    async def __call__(self, *, url: str, **kwargs):
        self.sent.append(url.rsplit("/", 1)[1])
        if self.during is not None:
            during, self.during = self.during, None
            await during()
        await anyio.sleep(self.delay)
        return 200, {"id": "x"}


_MOVE_YAML = _swap(
    _swap(
        _swap(
            YAML, "tools:\n", "tools:\n  - {id: look, url: 'https://api.test/look'}\n"
        ),
        "pipelines:\n",
        "pipelines:\n  - {id: lookup, steps: [{tool: look}]}\n"
        "  - {id: go, steps: [{tool: look, on: {ok: b.confirm}}]}\n",
    ),
    "handlers:\n",
    "handlers:\n  - {id: go, on: webhook.go, pipeline: go}\n",
)


@pytest.mark.parametrize("status", ["confirmed", "provisional"])
async def test_lookup_of_the_step_left_is_not_the_new_steps_booking(
    status: str,
) -> None:
    yaml = _swap(
        _MOVE_YAML,
        "      - id: confirm\n",
        "      - {id: quote, goal: Quote, pipeline: lookup}\n      - id: confirm\n",
    )
    http = _SlowHttp(during=lambda: rt.redirect("b.confirm", "moved meanwhile"))
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", status)
    await rt.redirect("b.quote", "go")
    booked = status == "confirmed"
    assert http.sent == (["look", "book"] if booked else ["look"])
    assert rt.state.outcome == ("booked" if booked else None)


async def test_caller_hears_the_result_of_a_request_a_webhook_started() -> None:
    http = _SlowHttp(delay=0.05)
    rt, _ = _rt(_MOVE_YAML, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    heard: list[str] = []

    async def webhook() -> None:
        await rt.on_external(ExternalEvent(kind="webhook", name="go", payload={}))

    async with anyio.create_task_group() as tg:
        tg.start_soon(webhook)
        await anyio.sleep(0.07)  # the look-up is back, the booking is on its way
        heard = await rt.on_user_text("hello?")
    assert http.sent == ["look", "book"]
    assert heard == ["Booked for Asha.", "Goodbye."]


@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
async def test_webhook_during_the_model_check_does_not_send_twice(yaml: str) -> None:
    class Slow:
        async def complete(self, messages, **kwargs):
            await rt.on_external(ExternalEvent(kind="webhook", name="x", payload={}))
            return await _AllowLLM(allow=True).complete(messages)

    yaml = _swap(
        _swap(yaml, "tools:\n", "tools:\n  - {id: n, url: 'https://api.test/n'}\n"),
        "handlers:\n",
        "handlers:\n  - {id: x, on: webhook.x, pipeline: note}\n",
    )
    yaml = _swap(
        yaml, "pipelines:\n", "pipelines:\n  - {id: note, steps: [{tool: n}]}\n"
    )
    http = _SlowHttp()
    rt, _ = _rt(yaml, http=http, intercept_llm=Slow())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["n", "book"] and rt.state.outcome == "booked"


async def test_yes_overtaken_by_a_correction_books_nothing() -> None:
    rt, http = await _blocked_on_date()
    _speak(rt, "That's 5 January, right?")
    evaluate = rt._director.evaluate

    async def overtaken(state, **kwargs):
        decision = await evaluate(state, **kwargs)
        if kwargs:
            return decision
        rt.log.append(
            SlotWriteEvent(
                key="date", value="2027-01-06", status="provisional", by="director"
            )
        )
        return decision

    rt._director.evaluate = overtaken  # type: ignore[method-assign]
    await rt.on_user_text("yes")
    assert http.calls == []
    assert rt.state.slots["date"].value == "2027-01-06"


async def test_refusal_during_a_pipelines_look_up_stops_the_booking() -> None:
    yaml = _swap(
        _MOVE_YAML,
        "steps: [{tool: create_booking}]",
        "steps: [{tool: look}, {tool: create_booking}]",
    )
    http = _SlowHttp(during=lambda: rt.redirect("b.collect", "do not book"))
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["look"] and rt.state.checkpoint_id == "b.collect"
    assert _logged_unsent(rt)


# -- what the caller heard ---------------------------------------------------


@pytest.mark.parametrize(
    ("line", "heard", "booked"),
    [
        ("5 January for Asha. Please confirm.", "5 January", False),
        ("Okay? So that's 5 January, right?", "Okay? So", False),
        ("Okay, so that's 5 January, right?", None, False),  # nobody knows
        ("Okay, so that's 5 January, right?", "Okay, so that's 5 January, righ", True),
        ("That's 5 January, right? Take your time.", "That's 5 January, right?", True),
    ],
)
async def test_yes_counts_only_if_the_question_was_heard(
    line: str, heard: str | None, booked: bool
) -> None:
    http = FakeHttp([(200, {})])
    agent = PlaybookAgent(
        Playbook.from_yaml(YAML),
        talker_llm=SequencedLLM([]),
        director_llm=SequencedLLM([_IDLE]),
        intercept_llm=_AllowLLM(allow=True),
        http=http,
    )
    rt = agent.runtime
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", "provisional")
    await rt.redirect("b.confirm", "supervisor")
    _speak(rt, line)
    agent.mark_interrupted(heard)
    await rt.on_user_text("yes")
    assert len(http.calls) == booked


async def test_a_host_note_after_the_read_back_does_not_cost_the_yes() -> None:
    rt, http = await _blocked_on_date()
    _speak(rt, "That's 5 January, right?")
    rt.log.append(UtteranceEvent(role="system", text="[3 minutes left]"))
    await rt.on_user_text("yes")
    assert len(http.calls) == 1


async def test_yes_to_a_question_about_another_detail_confirms_nothing() -> None:
    rt, http = _rt()
    await rt.start()
    _write(rt, "date", "2027-01-05", "provisional")
    await rt.redirect("b.confirm", "skipped ahead")
    _speak(rt, "May I have your name?")
    _write(rt, "name", "Asha")  # landed after that line was spoken
    await rt.on_user_text("yes")
    assert http.calls == []


async def test_yes_to_are_you_there_does_not_confirm_a_risky_tools_detail() -> None:
    yaml = _swap(
        YAML, 'goal: "Get name and date"', "goal: Get both\n        gate: hard"
    )
    said = {
        **_IDLE,
        "slots": {"name": "Asha", "date": "2027-01-05"},
        "advance": "b.confirm",
    }
    rt, http = _rt(yaml, [said, {**_IDLE, "advance": "b.confirm"}])
    await rt.start()
    await rt.on_user_text("Asha, 2027-01-05, book it")
    assert "still need confirmation" in (rt.state.steering_note or "")
    rt.log.append(UtteranceEvent(role="assistant", text="Are you still there?"))
    await rt.on_user_text("yes")
    assert http.calls == []


# -- nobody is stranded ------------------------------------------------------


async def test_budget_ends_a_held_step_though_the_model_repeats_the_detail() -> None:
    yaml = _swap(
        YAML,
        "        pipeline: book\n",
        "        pipeline: book\n        turn_budget: 1\n        on_failure: b.no\n",
    )
    yaml = _swap(
        yaml,
        "tools:\n",
        "      - {id: no, say_verbatim: Not booked., terminal: true}\ntools:\n",
    )
    rt, http = await _blocked_on_date(
        yaml, [{**_IDLE, "slots": {"date": "2027-01-05"}}] * 6
    )
    for _ in range(6):
        if not rt.state.ended:
            await rt.on_user_text("who is this?")
    assert rt.state.checkpoint_id == "b.no" and http.calls == []


@pytest.mark.parametrize("how", ["goodbye", "silence"])
@pytest.mark.parametrize("route", ["on_failure: b.other", "turn_budget: 9"])
async def test_wrap_up_step_does_not_hold_a_caller_who_left(
    how: str, route: str
) -> None:
    yaml = _swap(
        YAML,
        "tools:\n",
        "      - {id: other, terminal: true, outcome: no_deal}\ntools:\n",
    )
    yaml = _swap(
        yaml, "        pipeline: book\n", f"        pipeline: book\n        {route}\n"
    )
    yaml += (
        "interrupts:\n  - {id: goodbye, when: caller says goodbye, to: b.confirm}\n"
        "policies:\n  silence: {max_prompts: 0, then: b.confirm}\n"
    )
    rt, http = _rt(yaml, [{**_IDLE, "interrupt": "goodbye"}])
    await rt.start()
    if how == "goodbye":
        await rt._advance("b.confirm", "interrupt:goodbye", [])
        await rt._quiesce()
    else:
        await rt.on_external(ExternalEvent(kind="silence", name="silence", payload={}))
    assert rt.state.ended and http.calls == [] and _logged_unsent(rt)
    assert rt.state.outcome == ("no_deal" if "on_failure" in route else None)


async def test_changed_day_goes_back_to_search_for_a_new_time() -> None:
    yaml = _swap(
        YAML,
        "date: {type: date, required: true}",
        "date: {type: date, required: true, invalidates: [slot_id]}\n"
        "          slot_id: {type: str, resolve_from: {result: found}}",
    )
    yaml = _swap(
        yaml,
        "requires: [name, date]\npipelines",
        "requires: [name, date, slot_id]\npipelines",
    )
    yaml = _swap(
        yaml,
        '          - {when: "pipeline.ok", judge: expr, to: b.close}\n',
        '          - {when: "pipeline.ok", judge: expr, to: b.close}\n'
        '          - {when: "slots.slot_id is None", judge: expr, to: b.collect}\n',
    )
    rt, http = _rt(yaml, [{**_IDLE, "slots": {"date": "2027-01-06"}}])
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", "provisional")
    _write(rt, "slot_id", "s1")
    await rt.redirect("b.confirm", "go")
    _speak(rt, "5 January, right?")
    await rt.on_user_text("make it 2027-01-06")
    assert rt.state.checkpoint_id == "b.collect" and http.calls == []


# -- what was agreed is what is sent -----------------------------------------


_LOOK_FIRST = _swap(
    _MOVE_YAML,
    "steps: [{tool: create_booking}]",
    "steps: [{tool: look}, {tool: create_booking}]",
)


@pytest.mark.parametrize("status", ["provisional", "confirmed"])
async def test_date_changed_during_the_look_up_is_never_booked_as_it_was(
    status: str,
) -> None:
    async def change() -> None:
        rt.log.append(
            SlotWriteEvent(
                key="date",
                value="2027-01-06",
                status=status,
                by="director",
                correction=True,
            )
        )

    bodies: list = []

    async def http(*, url: str, **kwargs):
        if url.endswith("book"):
            bodies.append(kwargs["body"]["date"])
        elif not bodies and rt.state.slots["date"].value == "2027-01-05":
            await change()
        return 200, {}

    rt, _ = _rt(_LOOK_FIRST, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert bodies == (["2027-01-06"] if status == "confirmed" else [])


async def test_webhook_pipeline_rechecks_before_the_booking() -> None:
    async def change() -> None:
        _write(rt, "date", "2027-01-06")

    http = _SlowHttp(during=change)
    rt, _ = _rt(_LOOK_FIRST, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(ExternalEvent(kind="webhook", name="paid", payload={}))
    assert http.sent == ["look"] and _logged_unsent(rt)


async def test_refusal_counts_though_the_detail_was_settled_meanwhile() -> None:
    rt, http = await _blocked_on_date(DECLINE_YAML, [_DECLINE])
    evaluate = rt._director.evaluate

    async def overtaken(state, **kwargs):
        decision = await evaluate(state, **kwargs)
        if not kwargs:
            _write(rt, "date", "2027-01-05")
        return decision

    rt._director.evaluate = overtaken  # type: ignore[method-assign]
    await rt.on_user_text("no, leave it")
    assert http.calls == [] and rt.state.outcome == "declined"


async def test_run_once_holds_while_the_step_just_left_is_still_sending() -> None:
    yaml = _swap(YAML, "tier: irreversible", "tier: irreversible\n    run_once: true")
    http = _SlowHttp(delay=0.05)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")

    async def again() -> None:
        await anyio.sleep(0.01)
        await rt.redirect("b.collect", "wait")
        await rt.redirect("b.confirm", "back")
        await rt.on_user_text("hello?")

    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        tg.start_soon(again)
    assert http.sent == ["book"]


# -- playbooks without ``requires`` keep their behaviour ---------------------


def _plain(yaml: str) -> str:
    """The same playbook without any guard."""
    return _swap(
        _swap(yaml, "    requires: [name, date]\n", ""), "    tier: irreversible\n", ""
    )


async def test_unguarded_on_enter_tools_all_run_though_the_call_moves_on() -> None:
    yaml = _swap(_plain(ON_ENTER_YAML), "[create_booking]", "[create_booking, sms]")
    yaml = _swap(
        yaml, "tools:\n", "tools:\n  - {id: sms, url: 'https://api.test/sms'}\n"
    )
    http = _SlowHttp(during=lambda: rt.redirect("b.collect", "moved on"))
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["book", "sms"]


async def test_caller_does_not_wait_for_an_unguarded_look_up() -> None:
    yaml = _swap(
        YAML, "      - id: collect\n", "      - id: collect\n        on_enter: [look]\n"
    )
    yaml = _swap(
        yaml, "tools:\n", "tools:\n  - {id: look, url: 'https://api.test/look'}\n"
    )
    http = _SlowHttp(delay=5)
    rt, _ = _rt(yaml, http=http)
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.start)
        await anyio.sleep(0.01)
        with anyio.fail_after(1):
            await rt.on_user_text("what is your address?")
        tg.cancel_scope.cancel()


async def test_two_events_run_an_unguarded_tool_twice() -> None:
    yaml = _bare(YAML)
    http = _SlowHttp(delay=0.03)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    paid = ExternalEvent(kind="webhook", name="paid", payload={})
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_external, paid)
        tg.start_soon(rt.on_external, paid.model_copy())
    assert http.sent == ["book", "book"]


# -- questions, goodbyes and half answers ------------------------------------


@pytest.mark.parametrize("yaml", [_MOVE_YAML, _plain(_MOVE_YAML)])
async def test_side_question_during_the_booking_does_not_book_again(yaml: str) -> None:
    yaml = _swap(
        yaml, "[{tool: create_booking}]", "[{tool: create_booking, on: {ok: b.close}}]"
    )
    yaml = _swap(
        yaml,
        "      - id: close\n",
        "      - {id: faq, goal: Answer}\n      - id: close\n",
    )
    yaml += (
        "interrupts:\n  - {id: faq, when: asks something, to: b.faq, resume: true}\n"
    )
    http = _SlowHttp(during=lambda: rt._advance("b.faq", "interrupt:faq", []))
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    await rt.on_user_text("thanks")
    assert http.sent == ["book"] and rt.state.outcome == "booked"


async def test_interrupt_that_only_mentions_goodbye_still_asks() -> None:
    yaml = YAML + (
        "interrupts:\n"
        "  - {id: book, when: asks to book (never for a goodbye), to: b.confirm}\n"
    )
    rt, http = _rt(yaml)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", "provisional")
    await rt._advance("b.confirm", "interrupt:book", [])
    await rt._quiesce()
    assert not rt.state.ended and "date" in (rt.state.steering_note or "")


async def test_goodbye_is_honoured_while_an_unrelated_webhook_runs() -> None:
    yaml = _swap(
        TERMINAL_YAML,
        "handlers:\n",
        "handlers:\n  - {id: n, on: webhook.n, pipeline: n}\n",
    )
    yaml = _swap(yaml, "pipelines:\n", "pipelines:\n  - {id: n, steps: [{tool: n}]}\n")
    yaml = _swap(
        yaml,
        "tools:\n",
        "tools:\n  - {id: n, url: 'https://api.test/n', tier: compensable}\n",
    )
    http = _SlowHttp(delay=0.05)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    await rt.redirect("b.confirm", "go")
    async with anyio.create_task_group() as tg:
        tg.start_soon(
            rt.on_external, ExternalEvent(kind="webhook", name="n", payload={})
        )
        await anyio.sleep(0.01)
        await rt._apply_with_entry(
            [
                AdvanceEvent(
                    from_checkpoint="b.confirm",
                    to_checkpoint="b.confirm",
                    rule="interrupt:goodbye",
                )
            ],
            [],
        )
        assert rt.state.ended
    assert http.sent == ["n"]


def test_agreement_check_is_fast_on_a_looping_transcript() -> None:
    started = time.monotonic()
    assert not agrees("it is right " * 3000 + "no wait")
    assert time.monotonic() - started < 1


async def test_late_refusal_does_not_deny_a_booking_a_webhook_made() -> None:
    rt, http = await _blocked_on_date(DECLINE_YAML, [_DECLINE])
    evaluate = rt._director.evaluate

    async def overtaken(state, **kwargs):
        decision = await evaluate(state, **kwargs)
        if not kwargs:
            _write(rt, "date", "2027-01-05")
            rt._tell_waiting(await rt._quiesce())
        return decision

    rt._director.evaluate = overtaken  # type: ignore[method-assign]
    heard = await rt.on_user_text("no, leave it")
    assert len(http.calls) == 1 and rt.state.outcome == "booked"
    assert heard == ["Booked for Asha.", "Goodbye."]


async def test_goodbye_ends_an_unguarded_call_though_a_webhook_moves_it() -> None:
    yaml = _swap(
        _plain(YAML),
        "      - id: close\n",
        "      - id: close\n        on_enter: [look]\n",
    )
    yaml = _swap(
        yaml, "tools:\n", "tools:\n  - {id: look, url: 'https://api.test/look'}\n"
    )
    http = _SlowHttp(during=lambda: rt.redirect("b.collect", "webhook"))
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    await rt._advance("b.close", "interrupt:goodbye", [])
    assert rt.state.ended and rt.state.outcome == "booked"


async def test_changed_detail_does_not_repeat_a_charge_already_made() -> None:
    yaml = _swap(
        YAML,
        "tools:\n",
        "tools:\n  - {id: charge, method: POST, url: 'https://api.test/charge'}\n",
    )
    yaml = _swap(
        yaml, "[{tool: create_booking}]", "[{tool: charge}, {tool: create_booking}]"
    )

    async def change() -> None:
        _write(rt, "date", "2027-01-06")

    http = _SlowHttp(during=change)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    await rt.on_user_text("hello?")
    assert http.sent == ["charge"] and _logged_unsent(rt)
    assert "NOT done" in (rt.state.steering_note or "")


async def test_booking_dropped_after_a_charge_is_not_announced() -> None:
    yaml = _swap(
        YAML,
        "tools:\n",
        "tools:\n  - {id: charge, method: POST, url: 'https://api.test/charge'}\n",
    )
    yaml = _swap(
        yaml, "[{tool: create_booking}]", "[{tool: charge}, {tool: create_booking}]"
    )
    yaml = _swap(yaml, "gate: hard\n", "gate: hard\n        on_failure: b.sorry\n")
    yaml = _swap(
        yaml,
        "      - id: close\n",
        "      - {id: sorry, terminal: true, outcome: failed}\n      - id: close\n",
    )

    async def change() -> None:
        _write(rt, "date", "2027-01-06")

    http = _SlowHttp(during=change)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["charge"] and rt.state.outcome == "failed"
    assert _logged_unsent(rt)
    assert not any("Booked for" in m.text for m in rt.state.transcript)


async def test_tool_is_checked_against_its_own_step_after_the_call_left() -> None:
    yaml = _bare(YAML)
    yaml = _swap(
        yaml, "tools:\n", "tools:\n  - {id: look, url: 'https://api.test/look'}\n"
    )
    yaml = _swap(yaml, "pipeline: book\n", "on_enter: [look, create_booking]\n")
    yaml = _swap(yaml, '"pipeline.ok"', '"results.booking.ok"')
    yaml = _swap(
        yaml,
        "gate: hard\n",
        "gate: hard\n        slots: {phone: {type: str, required: true}}\n",
    )
    http = _SlowHttp(during=lambda: rt.redirect("b.collect", "wait"))
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["look"] and _logged_unsent(rt)
    assert "create_booking" not in (rt.state.steering_note or "")


async def test_run_once_on_enter_tool_is_not_sent_by_two_steps_at_once() -> None:
    yaml = _swap(
        ON_ENTER_YAML, "tier: irreversible", "tier: irreversible\n    run_once: true"
    )
    http = _SlowHttp(delay=0.05)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.01)
        await rt.redirect("b.collect", "wait")
        await rt.redirect("b.confirm", "back")
    assert http.sent == ["book"]


async def test_webhook_delivered_twice_runs_a_run_once_tool_once() -> None:
    yaml = _swap(_bare(YAML), "tier: comp", "run_once: true\n    tier: comp")
    http = _SlowHttp(delay=0.03)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    paid = ExternalEvent(kind="webhook", name="paid", payload={})
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_external, paid)
        tg.start_soon(rt.on_external, paid.model_copy())
    assert http.sent == ["book"]


_CHARGE_YAML = _swap(
    _swap(
        _swap(
            YAML,
            "tools:\n",
            "tools:\n  - {id: charge, method: POST, url: 'https://api.test/charge'}\n",
        ),
        "[{tool: create_booking}]",
        "[{tool: charge}, {tool: create_booking}]",
    ),
    "gate: hard\n",
    "gate: hard\n        on_failure: b.sorry\n",
).replace("      - id: close\n", "      - {id: sorry, goal: x}\n      - id: close\n")


@pytest.mark.parametrize("once", [False, True])
async def test_step_left_after_a_charge_does_not_charge_again(once: bool) -> None:
    yaml = _CHARGE_YAML
    if once:
        yaml = _swap(yaml, "test/charge'}", "test/charge', run_once: true}")
    http = _SlowHttp(during=lambda: rt.redirect("b.collect", "one question"))
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["charge"]
    for _ in range(2):
        await rt.redirect("b.confirm", "back")
    assert http.sent == ["charge"] and rt.state.checkpoint_id == "b.sorry"


async def test_untiered_run_once_tool_is_not_sent_by_two_entries() -> None:
    yaml = _swap(
        _plain(ON_ENTER_YAML),
        "    store_response_as",
        "    run_once: true\n    store_response_as",
    )
    http = _SlowHttp(delay=0.05)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.01)
        await rt.redirect("b.collect", "wait")
        await rt.redirect("b.confirm", "back")
    assert http.sent == ["book"]


async def test_second_webhook_skips_a_run_once_tool_but_runs_the_rest() -> None:
    yaml = _swap(
        _plain(YAML),
        "    store_response_as",
        "    run_once: true\n    store_response_as",
    )
    yaml = _swap(
        yaml,
        "tools:\n",
        "tools:\n  - {id: crm, method: POST, url: 'https://api.test/crm'}\n",
    )
    yaml = _swap(
        yaml, "[{tool: create_booking}]", "[{tool: create_booking}, {tool: crm}]"
    )
    http = _SlowHttp(delay=0.03)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    paid = ExternalEvent(kind="webhook", name="paid", payload={})
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_external, paid)
        tg.start_soon(rt.on_external, paid.model_copy())
    assert sorted(http.sent) == ["book", "crm", "crm"]


async def test_caller_does_not_wait_for_an_untiered_run_once_look_up() -> None:
    yaml = _swap(
        _plain(ON_ENTER_YAML),
        "    store_response_as",
        "    run_once: true\n    store_response_as",
    )
    http = _SlowHttp(delay=0.3)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.01)
        with anyio.fail_after(0.2):
            await rt.on_user_text("hello?")


async def test_nobody_is_asked_to_confirm_a_change_that_came_too_late() -> None:
    async def change() -> None:
        rt.log.append(
            SlotWriteEvent(
                key="date",
                value="2027-01-06",
                status="provisional",
                by="director",
                correction=True,
            )
        )

    http = _SlowHttp(during=change)
    rt, _ = _rt(_CHARGE_YAML, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["charge"] and rt.state.checkpoint_id == "b.sorry"
    assert "NOT done" in (rt.state.steering_note or "")


_CHARGE_ONCE_YAML = _swap(
    _CHARGE_YAML, "test/charge'}", "test/charge', run_once: true}"
)


async def test_changed_booking_is_not_sent_on_the_payment_for_the_old_one() -> None:
    async def change() -> None:
        _write(rt, "date", "2027-01-06")

    http = _SlowHttp(during=change)
    rt, _ = _rt(_CHARGE_ONCE_YAML, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["charge"] and rt.state.checkpoint_id == "b.sorry"


@pytest.mark.parametrize("first", ["webhook", "step"])
async def test_webhook_does_not_repeat_a_run_cut_short_after_a_charge(
    first: str,
) -> None:
    async def change() -> None:
        _write(rt, "date", "2027-01-06")

    http = _SlowHttp(during=change)
    rt, _ = _rt(_CHARGE_YAML, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    paid = ExternalEvent(kind="webhook", name="paid", payload={})
    if first == "webhook":
        await rt.on_external(paid)
    else:
        await rt.redirect("b.confirm", "go")
    assert http.sent == ["charge"]
    await rt.on_external(paid.model_copy())
    assert http.sent == ["charge"] and _logged_unsent(rt)


class _DeclinedHttp(_SlowHttp):
    """The charge is declined."""

    async def __call__(self, *, url: str, **kwargs):
        status, body = await super().__call__(url=url, **kwargs)
        return (402 if url.endswith("charge") else status), body


async def test_nothing_is_booked_when_the_only_charge_was_declined() -> None:
    http = _DeclinedHttp(delay=0.03)
    rt, _ = _rt(_CHARGE_ONCE_YAML, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    paid = ExternalEvent(kind="webhook", name="paid", payload={})
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_external, paid)
        tg.start_soon(rt.on_external, paid.model_copy())
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["charge"] and rt.state.checkpoint_id == "b.sorry"


async def test_declined_charge_that_no_longer_applies_does_not_block() -> None:
    yaml = _swap(
        _CHARGE_ONCE_YAML, "run_once: true}", "run_once: true, when: 'slots.card'}"
    )
    yaml = _swap(
        yaml,
        "          date: {type",
        "          card: {type: bool}\n          date: {type",
    )
    http = _DeclinedHttp()
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    rt.log.append(
        SlotWriteEvent(key="card", value=True, status="confirmed", by="director")
    )
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["charge"]
    rt.log.append(
        SlotWriteEvent(key="card", value=False, status="confirmed", by="director")
    )
    await rt.redirect("b.confirm", "pays in cash")
    assert http.sent == ["charge", "book"]


async def test_retrying_a_run_once_charge_does_not_turn_it_into_a_success() -> None:
    yaml = _swap(
        _CHARGE_ONCE_YAML,
        "{tool: charge}",
        "{tool: charge, on: {failed: {retry: 2, on_exhaust: b.sorry}}}",
    )
    http = _DeclinedHttp()
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["charge"] and rt.state.checkpoint_id == "b.sorry"


async def test_declined_charge_holds_back_a_tool_without_requires() -> None:
    http = _DeclinedHttp()
    yaml = _bare(_CHARGE_ONCE_YAML)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    paid = ExternalEvent(kind="webhook", name="paid", payload={})
    await rt.on_external(paid)
    await rt.on_external(paid.model_copy())
    assert http.sent == ["charge"]


async def test_run_once_tool_that_worked_still_lets_the_pipeline_go_on() -> None:
    http = _SlowHttp()
    rt, _ = _rt(_CHARGE_ONCE_YAML, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    paid = ExternalEvent(kind="webhook", name="paid", payload={})
    await rt.on_external(paid)
    _write(rt, "date", "2027-01-06")  # the same details would not be sent again
    _hear(rt, "yes, book the 6th")
    await rt.on_external(paid.model_copy())
    assert http.sent == ["charge", "book", "book"]


@pytest.mark.parametrize("other", ["charge_and_book", "note_charge"])
async def test_cut_short_charge_is_not_repeated_by_another_pipeline(other: str) -> None:
    yaml = _swap(_CHARGE_YAML, "paid, pipeline: book}", f"paid, pipeline: {other}}}")
    yaml = _swap(
        yaml,
        "pipelines:\n",
        "pipelines:\n"
        "  - {id: charge_and_book, steps: [{tool: charge}, {tool: create_booking}]}\n"
        "  - {id: note_charge, steps: [{tool: charge}]}\n",
    )

    async def change() -> None:
        _write(rt, "date", "2027-01-06")

    http = _SlowHttp(during=change)
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    await rt.on_external(ExternalEvent(kind="webhook", name="paid", payload={}))
    # A pipeline that does not book is another matter, e.g. a log entry that
    # the ``on_failure`` step shares with this one.
    again = [] if other == "charge_and_book" else ["charge"]
    assert http.sent == ["charge", *again]


# -- details of an irreversible tool are read back by default ---------------


def _said(advance: str | None = None, **slots) -> dict:
    return {"slots": slots, "advance": advance, "note": None}


def _status(rt: PlaybookRuntime, key: str) -> str:
    return rt.state.slots[key].status


async def test_misheard_name_is_read_back_before_an_irreversible_tool() -> None:
    verdicts = [
        _said("b.confirm", name="Asher", date="2027-01-05"),
        _said("b.confirm", name="Asha"),
        _said("b.confirm"),
    ]
    rt, http = _rt(YAML, verdicts)
    await rt.start()
    await rt.on_user_text("Asha, 5 January, book it")
    assert _status(rt, "name") == "provisional"
    assert "confirmation of: name, date" in (rt.state.steering_note or "")
    _speak(rt, "Asher, on 5 January. Is that right?")
    await rt.on_user_text("no, it's Asha")
    assert http.calls == []
    _speak(rt, "Asha, on 5 January. Is that right?")
    await rt.on_user_text("yes")
    assert len(http.calls) == 1 and rt.state.slots["name"].value == "Asha"


@pytest.mark.parametrize("yes", ["हाँ जी", "yes that's right", "haan ji, sahi hai"])
async def test_read_back_on_the_collecting_step_takes_a_natural_yes(yes: str) -> None:
    said = _said("b.confirm", name="Asha", date="2027-01-05")
    rt, http = _rt(YAML, [said, _said("b.confirm")])
    await rt.start()
    await rt.on_user_text("Asha, 5 January, book it")
    _speak(rt, "Asha, on 5 January. Is that right?")
    await rt.on_user_text(yes)
    assert len(http.calls) == 1


async def test_slot_level_soft_gate_opts_out_of_the_read_back() -> None:
    yaml = _swap(YAML, "required: true}", "required: true, gate: soft}")
    rt, _ = _rt(yaml, [_said(name="Asha", date="2027-01-05")])
    await rt.start()
    await rt.on_user_text("Asha, 5 January")
    assert (_status(rt, "name"), _status(rt, "date")) == ("confirmed", "provisional")


@pytest.mark.parametrize(
    "yaml", [COMPENSABLE_YAML, _bare(YAML)]
)
async def test_other_tools_do_not_add_a_read_back(yaml: str) -> None:
    rt, _ = _rt(yaml, [_said(name="Asha")])
    await rt.start()
    await rt.on_user_text("I am Asha")
    assert _status(rt, "name") == "confirmed"


async def test_soft_step_does_not_opt_its_slots_out() -> None:
    yaml = _swap(YAML, 'goal: "Get name and date"\n', 'goal: "x"\n        gate: soft\n')
    rt, _ = _rt(yaml, [_said(name="Asha")])
    await rt.start()
    await rt.on_user_text("I am Asha")
    assert _status(rt, "name") == "provisional"


def test_only_the_entity_the_tool_names_is_read_back() -> None:
    partner = (
        "      - id: partner\n"
        "        entity: partner\n"
        "        slots: {name: {type: str}}\n"
    )
    yaml = _swap(YAML, "      - id: close\n", partner + "      - id: close\n")
    pb = Playbook.from_yaml(
        _swap(yaml, "journeys:\n", "multi_entity: true\njourneys:\n")
    )
    assert pb.read_back("name", pb.checkpoint("b.collect"))
    assert not pb.read_back("name", pb.checkpoint("b.partner"))


async def test_soft_slot_of_someone_else_does_not_opt_the_caller_out() -> None:
    partner = (
        "      - id: partner\n"
        "        entity: partner\n"
        "        slots: {name: {type: str, gate: soft}}\n"
    )
    yaml = _swap(YAML, "      - id: collect\n", partner + "      - id: collect\n")
    yaml = _swap(yaml, "journeys:\n", "multi_entity: true\njourneys:\n")
    rt, http = _rt(yaml, [_said(name="Asher")])
    await rt.start()
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "skipped ahead")
    await rt.on_user_text("I am Asha")
    assert _status(rt, "name") == "provisional" and http.calls == []


async def test_partner_date_can_be_confirmed_on_its_own_step() -> None:
    yaml = _swap(YAML, 'goal: "Get name and date"\n', "entity: partner\n")
    yaml = _swap(
        yaml, "    requires: [name, date]\n", '    requires: ["partner:date"]\n'
    )
    yaml = _swap(yaml, "judge: llm, to: b.confirm, requires: [name, date]", "RULE")
    yaml = _swap(yaml, "RULE", "judge: llm, to: b.confirm, requires: [date]")
    yaml = _swap(yaml, "journeys:\n", "multi_entity: true\njourneys:\n")
    rt, http = _rt(yaml, [_said("b.confirm", date="2027-01-05"), _said("b.confirm")])
    await rt.start()
    await rt.on_user_text("5 January")
    assert "still need confirmation of: date" in (rt.state.steering_note or "")
    _speak(rt, "The 5th of January, right?")
    await rt.on_user_text("yes")
    assert len(http.calls) == 1


LLM_RULE = '{when: "agrees", judge: llm, to: b.confirm, requires: [name, date]}'
NAME_RULE = '{when: "slots.name", judge: expr, to: b.confirm, requires: [name]}'
NAME_YAML = _swap(
    _swap(YAML, "          date: {type: date, required: true}\n", ""),
    "    requires: [name, date]\n",
    "    requires: [name]\n",
)


async def test_waiting_for_a_yes_does_not_change_which_rule_fires() -> None:
    """The first matching rule moves on; the step that books asks."""
    later = '{when: "slots.name", judge: expr, to: b.close}'
    yaml = _swap(NAME_YAML, LLM_RULE, f"{NAME_RULE}\n          - {later}")
    rt, http = _rt(yaml, [_said(name="Asher"), _said()])
    await rt.start()
    await rt.on_user_text("I am Asha")
    assert rt.state.checkpoint_id == "b.confirm" and http.calls == []
    _speak(rt, "Asher, is that right?")
    await rt.on_user_text("yes")
    assert len(http.calls) == 1


async def test_auto_router_still_follows_the_matching_rule() -> None:
    router = (
        "      - id: route\n"
        "        auto: true\n"
        "        advance_when:\n"
        "          - {when: \"slots.name == 'x'\", judge: expr, to: b.close,"
        " requires: [name]}\n"
        "          - {when: \"slots.name == 'Asha'\", judge: expr, to: b.confirm,"
        " requires: [name]}\n"
    )
    yaml = _swap(NAME_YAML, LLM_RULE, NAME_RULE.replace("b.confirm", "b.route"))
    yaml = _swap(yaml, "      - id: confirm\n", router + "      - id: confirm\n")
    rt, http = _rt(yaml, [_said(name="Asha")])
    await rt.start()
    await rt.on_user_text("I am Asha")
    assert rt.state.checkpoint_id == "b.confirm" and http.calls == []


async def test_other_risky_tool_on_the_collecting_step_is_not_refused() -> None:
    """The name is still to be read back for the booking, not for this one."""
    code = "  - {id: code, url: 'https://api.test/code', tier: compensable}\n"
    verify = (
        "      - id: verify\n"
        "        slots: {name: {type: str, required: true}}\n"
        "        on_enter: [code]\n"
    )
    yaml = _swap(NAME_YAML, "tools:\n", "tools:\n" + code)
    yaml = _swap(yaml, "      - id: confirm\n", verify + "      - id: confirm\n")
    yaml = _swap(yaml, LLM_RULE, NAME_RULE.replace("b.confirm", "b.verify"))
    rt, _ = _rt(yaml, [_said(name="Asha")])
    await rt.start()
    await rt.on_user_text("I am Asha")
    assert _runs(rt) == ["code"]


async def _read_back(yaml: str = YAML, verdicts=(), line="Asher, on 5 January?", **kw):
    """The Talker has read both details back on the collecting step."""
    first = _said("b.confirm", name="Asher", date="2027-01-05")
    rt, http = _rt(yaml, [first, *verdicts], **kw)
    await rt.start()
    await rt.on_user_text("Asha, 5 January, book it")
    _speak(rt, line)
    return rt, http


async def test_yes_to_the_old_value_does_not_confirm_the_corrected_one() -> None:
    go = _said("b.confirm")
    rt, http = await _read_back(verdicts=[_said(name="Asha"), go, go])
    before = rt.state.version - 1
    await rt.on_user_text("no, Asha")
    _speak(rt, "Sorry, one moment. Asher, was it?", version=before)
    await rt.on_user_text("yes")
    assert http.calls == [] and _status(rt, "name") == "provisional"
    _speak(rt, "Asha, on 5 January. Is that right?")
    await rt.on_user_text("yes")
    assert len(http.calls) == 1


@pytest.mark.parametrize("said", ["Hold it!", "hold that", "okay?", "yes?"])
async def test_not_a_yes_on_the_collecting_step(said: str) -> None:
    rt, http = await _read_back(verdicts=[_said("b.confirm")])
    await rt.on_user_text(said)
    assert http.calls == [] and _status(rt, "name") == "provisional"


@pytest.mark.parametrize(
    "extra",
    [
        "strict: true",
        'say_verbatim: "Who and when?"',
        'say_verbatim: "Any note? {{ slots.name_note }} {{ slots.date_note }}"',
    ],
)
async def test_yes_to_a_script_that_leaves_the_details_out(extra: str) -> None:
    goal = 'goal: "Get name and date"\n'
    yaml = _swap(YAML, goal, f"{goal}        {extra}\n")
    rt, http = await _read_back(yaml, [_said("b.confirm")])
    await rt.on_user_text("yes")
    assert http.calls == [] and _status(rt, "name") == "provisional"


@pytest.mark.parametrize("date", ["slots.date", "slots['date']", "views.day"])
async def test_yes_to_a_script_that_reads_the_details_back(date: str) -> None:
    goal = 'goal: "Get name and date"\n'
    script = f'say_verbatim: "{{{{ slots.name }}}} on {{{{ {date} }}}}?"'
    yaml = _swap(YAML, goal, f"{goal}        {script}\n")
    yaml = _swap(yaml, "journeys:\n", 'views: {day: "slots.date"}\njourneys:\n')
    rt, http = await _read_back(yaml, [_said("b.confirm")])
    await rt.on_user_text("yes")
    assert len(http.calls) == 1


async def test_yes_while_something_is_missing_confirms_nothing_else() -> None:
    rule = _swap(LLM_RULE, "[name, date]", "[name, date, city]")
    yaml = _swap(YAML, LLM_RULE, rule)
    slot = "          date: {type: date, required: true}\n"
    yaml = _swap(yaml, slot, slot + "          city: {type: str}\n")
    rt, _ = await _read_back(yaml, [_said()], line="Which city, Pune?")
    assert "still need: city" in (rt.state.steering_note or "")
    await rt.on_user_text("yes")
    assert _status(rt, "name") == _status(rt, "date") == "provisional"


@pytest.mark.parametrize("anchored", [True, False])
async def test_correction_after_the_yes_replaces_the_confirmed_detail(
    anchored: bool,
) -> None:
    """The model often cannot quote it: "it ends in h a, not h e r"."""
    extras = (
        "      - {id: extras, goal: x, advance_when: [{when: ok, to: b.confirm}]}\n"
    )
    yaml = _swap(YAML, "      - id: confirm\n", extras + "      - id: confirm\n")
    yaml = _swap(yaml, LLM_RULE, LLM_RULE.replace("b.confirm", "b.extras"))
    first = _said("b.extras", name="Asher", date="2027-01-05")
    rt, http = _rt(
        yaml, [first, _said("b.extras"), _said(name="Asha"), _said("b.confirm")]
    )
    await rt.start()
    await rt.on_user_text("Asha, 5 January")
    _speak(rt, "Asher, on 5 January?")
    await rt.on_user_text("yes")
    assert _status(rt, "name") == "confirmed"
    await rt.on_user_text("no, Asha" if anchored else "it ends in h a, not h e r")
    assert rt.state.slots["name"].value == "Asha"
    await rt.on_user_text("ok, go on")
    assert rt.state.checkpoint_id == "b.confirm" and http.calls == []


async def test_yes_to_a_changed_value_replaces_the_old_one() -> None:
    """ "Is it Asha, then?" "yes": the new value has no words in the turn."""
    first = _said("b.confirm", name="Asher")
    yaml = _swap(NAME_YAML, LLM_RULE, NAME_RULE)
    rt, http = _rt(yaml, [first, _said(name="Asha"), _said()])
    await rt.start()
    await rt.on_user_text("I want to book, Asher I guess")
    assert rt.state.checkpoint_id == "b.confirm"
    _speak(rt, "Sorry, is it Asha, then?")
    await rt.on_user_text("yes please")
    assert http.calls == [] and rt.state.slots["name"].value == "Asha"
    _speak(rt, "Asha. Shall I book it?")
    await rt.on_user_text("yes")
    assert len(http.calls) == 1


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("yes_takes, correction_takes", [(0.02, 0.06), (0.06, 0.02)])
async def test_correction_overlapping_the_yes_is_not_lost(
    yes_takes: float, correction_takes: float, held: bool
) -> None:
    rt, http = await _read_back(verdicts=[_said()])
    if held:  # on the step that books: the "yes" would send it right away
        rt, http = _rt(_swap(NAME_YAML, LLM_RULE, NAME_RULE), [_said()])
        await rt.start()
        _write(rt, "name", "Asher", "provisional")
        await rt.redirect("b.confirm", "go")
        _speak(rt, "Asher, is that right?")
    takes = {"yes": yes_takes, "no, Asha": correction_takes}

    class Slow:
        async def complete(self, messages, **kwargs) -> str:
            said = rt.state.transcript[-1].text
            await anyio.sleep(takes[said])
            return json.dumps(_said(name="Asha") if "Asha" in said else _said())

    rt._director._llm = Slow()
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "yes")
        await anyio.sleep(0.005)
        tg.start_soon(rt.on_user_text, "no, Asha")
    name = rt.state.slots["name"]
    assert (name.value, name.status) == ("Asha", "provisional") and http.calls == []


async def test_repeating_an_open_detail_does_not_cut_the_line_short() -> None:
    rt, _ = _rt(YAML, [_said(name="Asha")])
    await rt.start()
    await rt.on_user_text("I am Asha")
    before = rt.state.version
    await rt.on_user_text("do you have parking")
    assert rt.state.version == before + 1  # the caller's words, nothing else


async def test_soft_booking_step_reads_back_and_books() -> None:
    """The verdict lands mid-line on a soft step: the held step waits for it."""

    class Talk:
        async def stream(self, messages, **kwargs):
            for word in "Asha, is that right?".split(" "):
                await anyio.sleep(0.01)
                yield word + " "

    class Slow(SequencedLLM):
        async def complete(self, messages, **kwargs) -> str:
            await anyio.sleep(0.02)
            return await super().complete(messages, **kwargs)

    noted = {**_said(name="Asha"), "note": "stay friendly"}
    yaml = _swap(NAME_YAML, LLM_RULE, NAME_RULE)
    yaml = _swap(yaml, "gate: hard\n", "gate: soft\n")
    http = FakeHttp([(200, {})])
    agent = PlaybookAgent(
        Playbook.from_yaml(yaml),
        talker_llm=Talk(),
        director_llm=Slow([noted]),
        intercept_llm=_AllowLLM(allow=True),
        http=http,
    )
    await agent.runtime.start()
    _write(agent.runtime, "name", "Asha", "provisional")
    await agent.runtime.redirect("b.confirm", "go")
    await agent.turn("hello")
    await agent.turn("yes")
    assert len(http.calls) == 1


async def test_repeating_a_confirmed_detail_does_not_reopen_it() -> None:
    rt, _ = _rt(YAML, [_said(name="ASHA")])
    await rt.start()
    _write(rt, "name", "Asha")
    await rt.on_user_text("as I said, Asha")
    assert _status(rt, "name") == "confirmed"


async def test_yes_overtaken_on_the_collecting_step_books_nothing() -> None:
    rt, http = await _read_back(verdicts=[_said("b.confirm")])
    inner = rt._director.evaluate

    async def evaluate(state, *a, **kw):
        out = await inner(state, *a, **kw)
        if not kw.get("expr_only") and rt.state.slots["name"].value == "Asher":
            _write(rt, "name", "Asha", "provisional")
        return out

    rt._director.evaluate = evaluate
    await rt.on_user_text("yes")
    assert http.calls == [] and rt.state.slots["name"].value == "Asha"


async def test_rewound_line_is_not_what_a_yes_answers() -> None:
    rt, http = await _blocked_on_date()
    _speak(rt, "Asha, on 5 January?")
    first = rt.state.version + 1
    await rt.on_user_text("no, the 6th")
    _speak(rt, "The 6th, then?")
    last = rt.state.version
    rt.log.append(
        RevertEvent(superseded_from=first, superseded_to=last, reason="wrong turn")
    )
    assert rt.state.spoke_from_version == 0 and http.calls == []


async def test_yes_to_the_recovery_line_confirms_nothing() -> None:
    class Down:
        async def stream(self, messages, **kw):
            raise RuntimeError("down")
            yield ""

    agent = PlaybookAgent(
        Playbook.from_yaml(YAML),
        talker_llm=Down(),
        director_llm=SequencedLLM([_said("b.confirm", name="Asher")]),
        http=FakeHttp([]),
    )
    chunks = [c async for c in agent.stream_turn("I am Asha")]
    assert RECOVERY_LINE in "".join(c.text for c in chunks)
    assert agent.runtime.state.spoke_from_version == 0


async def test_yes_to_a_greeting_that_failed_confirms_nothing() -> None:
    class Down:
        async def stream(self, messages, **kw):
            raise RuntimeError("down")
            yield ""

    agent = PlaybookAgent(
        Playbook.from_yaml(YAML),
        talker_llm=Down(),
        director_llm=SequencedLLM([_IDLE]),
        intercept_llm=_AllowLLM(allow=True),
        http=FakeHttp([]),
    )
    chunks = [c async for c in agent.greet()]
    assert RECOVERY_LINE in "".join(c.text for c in chunks)
    assert agent.runtime.state.spoke_from_version == 0


async def test_without_requires_a_date_still_needs_the_narrow_yes() -> None:
    yaml = _bare(YAML)
    rt, _ = await _read_back(yaml, [_said("b.confirm")])
    await rt.on_user_text("haan ji")
    assert _status(rt, "date") == "provisional"


@pytest.mark.parametrize(
    "said, yes",
    [
        ("haanji", True),
        ("हाँजी", True),
        ("um, yes", True),
        ("acha theek hai", True),
        ("acha", False),
        ("um", False),
        ("um, no", False),
        ("yes, 98766", False),
    ],
)
def test_spoken_variants_of_yes(said: str, yes: bool) -> None:
    assert agrees(said) is yes


HANDLER_ONLY = _swap(YAML, "        pipeline: book\n", "")


def test_webhook_that_can_beat_the_step_warns(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        Playbook.from_yaml(YAML)
    assert "before a step that runs it has read 'name' back" in caplog.text


def test_webhook_only_tool_must_say_how_its_details_are_settled() -> None:
    with pytest.raises(ValueError, match="nothing reads 'name' back"):
        Playbook.from_yaml(HANDLER_ONLY)


@pytest.mark.parametrize("gate", ["hard", "soft"])
def test_webhook_only_tool_accepts_an_explicit_gate(gate: str) -> None:
    slot = "name: {type: str, required: true"
    Playbook.from_yaml(_swap(HANDLER_ONLY, slot, f"{slot}, gate: {gate}"))


async def test_confident_verdict_does_not_skip_the_read_back() -> None:
    said = {**_said(name="Asha"), "confidence": {"name": 0.99}}
    rt, _ = _rt(YAML, [said])
    rt._director._fast_release = True
    await rt.start()
    await rt.on_user_text("I am Asha")
    assert _status(rt, "name") == "provisional"
