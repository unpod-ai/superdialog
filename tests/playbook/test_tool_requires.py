"""ToolSpec.requires: a risky tool is gated on ITS OWN details, whichever step runs it.

Regression: the interception guard read required slots off the step that runs
the tool. A booking step usually declares none (the previous step collected
them), so the guard had nothing to check and the POST went out unconfirmed.
"""

import logging
import textwrap

import pytest

from superdialog.playbook.agent import PlaybookAgent
from superdialog.playbook.events import (
    DegradedEvent,
    ExternalEvent,
    SlotWriteEvent,
    SpeechCorrectionEvent,
    SteeringNoteEvent,
    ToolCallEvent,
    UtteranceEvent,
)
from superdialog.playbook.holds import agrees
from superdialog.playbook.models import Playbook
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
            gate: hard
            pipeline: book
            say_verbatim: "Booked for {{ slots.name }}."
            advance_when:
              - {when: "pipeline.ok", judge: expr, to: b.close}
          - id: close
            say_verbatim: "Goodbye."
            terminal: true
            outcome: booked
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


def _rt(
    yaml: str = YAML, verdicts=(), http=None, **kw
) -> tuple[PlaybookRuntime, FakeHttp]:
    http = http or FakeHttp([(200, {"id": "x"})])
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
        Playbook.from_yaml(YAML), director_llm=Recording([given, _IDLE]), http=http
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
        "      - {id: cancel, on_enter: [create_booking]}\ntools:\n",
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
              - {id: submit, on_enter: [file]}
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
    "text", ["Yes, that's right.", "correct", "haan ji", "हाँ जी", "ठीक है", "जी हाँ।"]
)
def test_plain_agreement(text: str) -> None:
    assert agrees(text)


@pytest.mark.parametrize(
    "text",
    ["", "yes, make it the 6th", "no", "not right", "yes but wait", "yesterday"]
    + ["right?", "ha ha", "it's fine", "जी?"],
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
    )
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
    yaml = _swap(ON_ENTER_YAML, "    requires: [name, date]\npipelines", "pipelines")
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

    yaml = _swap(YAML, "gate: hard", f"gate: hard\n        strict: {strict}")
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
    bare = YAML.replace("    requires: [name, date]\npipelines", "pipelines")
    assert bare != YAML
    with caplog.at_level(logging.WARNING):
        Playbook.from_yaml(bare)
    assert "create_booking" in caplog.text and "requires" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        Playbook.from_yaml(YAML)
    assert "create_booking" not in caplog.text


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
        http=http,
    )
    await rt.start()
    if status:
        for k, v in (("name", "Asha"), ("service", "massage"), ("date", "2027-01-05")):
            _write(rt, k, v, status)
    await rt.redirect("booking.confirm", "skipped ahead")
    assert http.calls == []
    assert rt.state.outcome is None
