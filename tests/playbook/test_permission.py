"""An irreversible tool is sent only on the caller's go-ahead for its details."""

import json
import textwrap

import anyio
import pytest

from superdialog.playbook.agent import PlaybookAgent
from superdialog.playbook.events import (
    AdvanceEvent,
    EventLog,
    ExternalEvent,
    PermissionEvent,
    SlotWriteEvent,
    SpeechCorrectionEvent,
    SteeringNoteEvent,
    ToolCallEvent,
    UtteranceEvent,
)
from superdialog.playbook.holds import opens_with_yes
from superdialog.playbook.models import Playbook
from superdialog.playbook.render import render_template, render_view
from superdialog.playbook.runtime import PlaybookRuntime
from superdialog.playbook.state import ConversationState
from tests.playbook.test_send_once import (
    OFF,
    PAID,
    RETRY_YAML,
    Http,
    _cancellable,
    _no_backoff,
)
from tests.playbook.test_tool_requires import (
    _DECLINE,
    _IDLE,
    DECLINE_YAML,
    ON_ENTER_YAML,
    YAML,
    _hear,
    _rt,
    _said,
    _speak,
    _status,
    _swap,
    _write,
)

__all__ = ["_no_backoff"]  # the fixture

YES = {"answers_permission": True, "agrees": True, "changes_or_stops": False}
NO = {
    "answers_permission": True,
    "agrees": False,
    "changes_or_stops": True,
    "declines": True,
}
WAIT = {**NO, "declines": False}
ASIDE = {"answers_permission": False, "agrees": False, "changes_or_stops": False}
CHANGE = {"answers_permission": True, "agrees": True, "changes_or_stops": True}
VAGUE = {**ASIDE, "answers_permission": True}
ASK = "Asha, on 5 January. Shall I book it?"


class Judge:
    """The permission model: answers in turn, then the last one again."""

    def __init__(self, *answers: object) -> None:
        self.answers, self.seen = list(answers), []

    async def complete(self, messages, **kwargs) -> str:
        self.seen.append(messages[1]["content"])
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, str) else json.dumps(answer)


async def _asked(
    *answers: object, yaml: str = YAML, verdicts=(), http=None, date="provisional"
):
    """In the booking step; the agent has just asked whether to book."""
    http = http or Http()
    judge = Judge(*answers)
    rt, _ = _rt(yaml, verdicts, http=http, intercept_llm=judge)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", date)
    await rt.redirect("b.confirm", "go")
    _speak(rt, ASK)
    return rt, http, judge


# -- during the caller's turn ------------------------------------------------


async def test_yes_to_the_question_books() -> None:
    rt, http, judge = await _asked(YES)
    await rt.on_user_text("yes")
    assert http.sent == ["book"] and rt.state.outcome == "booked"
    assert len(judge.seen) == 1  # asked once for the turn, not per check


async def test_yes_to_something_else_neither_books_nor_settles_a_detail() -> None:
    rt, http, _ = await _asked(ASIDE, YES)
    _speak(rt, "By the way, will you need parking?")
    await rt.on_user_text("yes")
    assert http.sent == [] and _status(rt, "date") == "provisional"
    _speak(rt, ASK)
    await rt.on_user_text("yes")
    assert http.sent == ["book"]


async def test_the_agent_is_told_to_ask_for_permission() -> None:
    rt, _, _ = await _asked(NO)
    prompt = render_view(rt._pb, rt.state).messages[0]["content"]
    assert "Shall I book it?" in prompt and "confirmation of: date" in prompt
    rt, _, _ = await _asked(NO, date="confirmed")
    await rt.on_user_text("hmm, hold on")
    assert not rt.state.called_at
    prompt = render_view(rt._pb, rt.state).messages[0]["content"]
    assert "Shall I book it?" in prompt and "has not agreed" in prompt


@pytest.mark.parametrize(
    "answer",
    [
        RuntimeError("down"),
        "not json",
        "[]",
        {},
        {"agrees": True},
        {**YES, "agrees": "true"},
        {**YES, "changes_or_stops": None},
        {**YES, "answers_permission": False},
        {"allow": True},
        CHANGE,
    ],
)
async def test_anything_but_a_clear_yes_sends_nothing(answer: object) -> None:
    rt, http, _ = await _asked(answer)
    await rt.on_user_text("yes")
    assert http.sent == []


async def test_asking_twice_in_vain_ends_on_the_failure_step() -> None:
    rt, http, _ = await _asked(RuntimeError("down"))
    await rt.on_user_text("yes")
    assert rt.state.checkpoint_id == "b.confirm"
    _speak(rt, ASK)
    await rt.on_user_text("yes")
    assert http.sent == [] and rt.state.checkpoint_id == "b.unbooked"


@pytest.mark.parametrize("answer", [ASIDE, CHANGE, WAIT])
async def test_questions_and_corrections_do_not_use_up_the_patience(answer) -> None:
    rt, http, judge = await _asked(answer, date="confirmed")
    for text in ("is there parking?", "how long is it?", "make it later", "and you?"):
        await rt.on_user_text(text)
        _speak(rt, ASK)
    assert rt.state.checkpoint_id == "b.confirm" and http.sent == []
    assert len(judge.seen) == 5  # once on entry, once per turn


async def test_a_no_before_the_question_was_asked_does_not_count() -> None:
    rt, http, _ = await _asked(NO, date="confirmed", verdicts=[_said("b.confirm")])
    await rt._advance("b.collect", "llm:0", [])
    await rt.on_user_text("so")  # enters the step again: not asked there yet
    assert rt.state.checkpoint_id == "b.confirm" and rt.state.refusals == 0
    await rt.on_user_text("not yet")
    assert rt.state.checkpoint_id == "b.confirm" and rt.state.refusals == 1
    await rt.on_user_text("no")
    assert rt.state.checkpoint_id == "b.unbooked" and http.sent == []


@pytest.mark.parametrize("first", ["no", "no, wait"])
async def test_no_then_okay_is_no_go_ahead(first: str) -> None:
    """One answer in two lines: the agent has not asked again in between."""
    rt, http, _ = await _asked(NO, YES, date="confirmed")
    rt._intercept_llm = Judge(WAIT, YES)
    await rt.on_user_text(first)
    await rt.on_user_text("okay")
    assert http.sent == []
    _speak(rt, ASK)
    await rt.on_user_text("okay")
    assert http.sent == ["book"]


async def test_caller_can_leave_after_a_refusal() -> None:
    rt, http, _ = await _asked(NO, yaml=DECLINE_YAML, verdicts=[_said(), _DECLINE])
    await rt.on_user_text("not yet")
    await rt.on_user_text("no, leave it")
    assert rt.state.outcome == "declined" and http.sent == []


@pytest.mark.parametrize(
    "answer, outcome", [(NO, "declined"), (ASIDE, None), (WAIT, None)]
)
async def test_yes_to_shall_i_leave_it_leaves(answer, outcome) -> None:
    """Only when it is about the booking: "yes" to anything else is no refusal."""
    rt, http, _ = await _asked(
        answer, yaml=DECLINE_YAML, verdicts=[_DECLINE], date="confirmed"
    )
    _speak(rt, "No problem. Shall I leave it, then?")
    await rt.on_user_text("yes")
    assert rt.state.outcome == outcome and http.sent == []


OWN = "        slots: {diet: {type: str, required: true SLOT}}\n"


async def _with_own_detail(step: str, slot: str, *verdicts: dict):
    """The booking step asks for one more detail, which the tool does not list."""
    own = f"        gate: {step}\n" + OWN.replace(" SLOT", slot)
    yaml = _swap(
        DECLINE_YAML, "        pipeline: book\n", own + "        pipeline: book\n"
    )
    rt, http, _ = await _asked(YES, yaml=yaml, verdicts=verdicts, date="confirmed")
    assert http.sent == []
    _speak(rt, "Any diet I should note?")
    return rt, http


@pytest.mark.parametrize("step", ["hard", "soft"])
@pytest.mark.parametrize("slot", ["", ", gate: hard", ", gate: soft"])
async def test_a_detail_of_the_booking_step_itself_can_be_agreed_to(
    step: str, slot: str
) -> None:
    diet = {**_IDLE, "slots": {"diet": "vegan"}}
    rt, http = await _with_own_detail(step, slot, diet, _IDLE)
    await rt.on_user_text("vegan")
    if not http.sent:
        _speak(rt, f"Vegan. {ASK}")
        await rt.on_user_text("yes")
    assert http.sent == ["book"] and rt.state.outcome == "booked"


async def test_a_yes_before_the_own_detail_was_read_back_does_not_settle_it() -> None:
    diet = {**_IDLE, "slots": {"diet": "vegan"}}
    rt, http = await _with_own_detail("hard", "", diet, _IDLE)
    await rt.on_user_text("vegan")
    await rt.on_user_text("yes")  # the agent has not spoken since
    assert http.sent == [] and _status(rt, "diet") == "provisional"


async def test_caller_can_decline_while_the_own_detail_is_missing() -> None:
    rt, http = await _with_own_detail("soft", "", _DECLINE)
    assert "diet" in (rt.state.steering_note or "")
    await rt.on_user_text("no, leave it, I don't want it any more")
    assert rt.state.outcome == "declined" and http.sent == []


async def test_no_counts_while_the_own_detail_is_open() -> None:
    """Even if the Director never sees a rule for it."""
    diet = {**_IDLE, "slots": {"diet": "vegan"}}
    rt, http = await _with_own_detail("hard", "", diet, _IDLE)
    rt._intercept_llm = Judge(NO)
    await rt.on_user_text("vegan")
    for _ in range(2):
        assert not rt.state.ended
        _speak(rt, f"Vegan. {ASK}")
        await rt.on_user_text("no, forget it")
    assert rt.state.checkpoint_id == "b.unbooked" and http.sent == []


async def test_a_yes_about_one_own_detail_does_not_settle_the_other() -> None:
    diet = {**_IDLE, "slots": {"diet": "vegan"}}
    seat = {**_IDLE, "slots": {"seat": "yes"}}
    other = "\n          seat: {type: str, required: true}\n"
    own = "        gate: hard\n        slots:\n"
    own += "          diet: {type: str, required: true}" + other
    line = "        pipeline: book\n"
    yaml = _swap(DECLINE_YAML, line, own + line)
    rt, http, _ = await _asked(YES, yaml=yaml, verdicts=[diet, seat, _IDLE])
    _write(rt, "date", "2027-01-05")
    _speak(rt, "Any diet I should note?")
    await rt.on_user_text("vegan")
    _speak(rt, "Would you like a window seat?")
    await rt.on_user_text("yes")
    assert http.sent == [] and _status(rt, "diet") == "provisional"
    _speak(rt, f"Vegan, a window seat. {ASK}")
    await rt.on_user_text("yes")
    assert http.sent == ["book"]


async def test_an_own_hard_detail_of_a_compensable_tool_can_be_confirmed() -> None:
    diet = {**_IDLE, "slots": {"diet": "vegan"}}
    own = "        gate: hard\n" + OWN.replace(" SLOT", "")
    line = "        pipeline: book\n"
    yaml = _swap(DECLINE_YAML, line, own + line)
    yaml = _swap(yaml, "tier: irreversible", "tier: compensable")
    rt, http, _ = await _asked(YES, yaml=yaml, verdicts=[diet, _IDLE])
    _write(rt, "date", "2027-01-05")
    await rt.on_user_text("vegan")
    assert http.sent == []
    _speak(rt, "Vegan, is that right?")
    await rt.on_user_text("yes")
    assert http.sent == ["book"]


@pytest.mark.parametrize("answer", [RuntimeError("down"), "not json", {}, VAGUE])
async def test_a_failed_check_is_not_taken_for_a_refusal(answer: object) -> None:
    rt, http, _ = await _asked(
        answer, yaml=DECLINE_YAML, verdicts=[_DECLINE], date="confirmed"
    )
    await rt.on_user_text("yes")
    assert not rt.state.ended and http.sent == []


@pytest.mark.parametrize("date", ["confirmed", "provisional"])
async def test_a_correction_keeps_the_caller_in_only_once(date: str) -> None:
    rt, http, _ = await _asked(NO, yaml=DECLINE_YAML, verdicts=[_DECLINE], date=date)
    note = "You already have name=Asha; acknowledge it."
    rt.log.append(SteeringNoteEvent(text=note, kind="repair"))
    await rt.on_user_text("I told you already!")
    assert not rt.state.ended
    _speak(rt, f"Sorry about that. {ASK}")
    await rt.on_user_text("no, leave it, I don't want it any more")
    assert rt.state.outcome == "declined" and http.sent == []


# -- a yes in the caller's own words -----------------------------------------


@pytest.mark.parametrize(
    "said, yes",
    [
        ("yes", True),
        ("Yes, that's right, the 5th.", True),
        ("okay great, please go ahead and book it", True),
        ("sounds good", True),
        ("haan ji, book kar dijiye", True),
        ("yes, the first of January please", True),
        ("yes, first of all tell me the price", False),
        ("yes, can you make it for five", False),
        ("yes, first check the price", False),
        ("okay, that is the wrong day", False),
        ("yes, but on the 6th", False),
        ("Okay, and is there parking?", False),
        ("yes, actually no", False),
        ("haan, lekin 6 tarikh ko", False),
        ("okay, wait", False),
        ("the 5th", False),
        ("", False),
    ],
)
def test_opens_with_yes(said: str, yes: bool) -> None:
    assert opens_with_yes(said) is yes


@pytest.mark.parametrize(
    "tier, sent", [("irreversible", ["book"]), ("compensable", [])]
)
async def test_a_longer_yes_settles_the_date_of_an_irreversible_tool(
    tier: str, sent: list[str]
) -> None:
    """Only there does the permission check judge the whole answer as well."""
    yaml = _swap(YAML, "tier: irreversible", f"tier: {tier}")
    rt, http, _ = await _asked(YES, yaml=yaml)
    await rt.on_user_text("yes, that's right, the 5th please")
    assert http.sent == sent


HOLD = """
  - id: hold_slot
    method: POST
    url: "https://api.test/hold"
    tier: compensable
"""


@pytest.mark.parametrize("requires", ["", "    requires: [date]\n"])
async def test_a_detail_that_a_compensable_tool_needs_too_takes_a_plain_yes(
    requires: str,
) -> None:
    """That tool runs without the permission check."""
    yaml = _swap(YAML, "pipelines:\n", f"{HOLD[1:]}{requires}pipelines:\n")
    rt, http, _ = await _asked(YES, yaml=yaml)
    await rt.on_user_text("yes, that's right, the 5th please")
    assert http.sent == [] and _status(rt, "date") == "provisional"
    _speak(rt, ASK)
    await rt.on_user_text("yes")
    assert http.sent == ["book"]


@pytest.mark.parametrize(
    "tier, line, said, step",
    [
        ("irreversible", "Asha, 5 January, right?", "Yes, that's right", "confirm"),
        ("irreversible", "Asha, 5 January, right?", "yes, but the 6th", "collect"),
        ("irreversible", "", "Yes, that's right", "collect"),
        ("compensable", "Asha, 5 January, right?", "Yes, that's right", "collect"),
    ],
)
async def test_yes_to_a_read_back_the_agent_gave_unprompted(
    tier: str, line: str, said: str, step: str
) -> None:
    yaml = _swap(YAML, "tier: irreversible", f"tier: {tier}")
    judge = Judge(ASIDE)
    rt, _ = _rt(yaml, [_said("b.confirm")], http=Http(), intercept_llm=judge)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", "provisional")
    if line:
        _speak(rt, line)
    await rt.on_user_text(said)
    assert rt.state.checkpoint_id == f"b.{step}"


async def test_the_agent_is_told_when_a_date_could_not_be_read() -> None:
    """It saw the caller say it, and took it for settled."""
    rt, _ = _rt(YAML, [_said("b.confirm", name="Asha", date="some time soon")])
    await rt.start()
    await rt.on_user_text("Asha, some time soon")
    note = rt.state.steering_note or ""
    assert rt.state.checkpoint_id == "b.collect"
    assert "said for date was not clear" in note and "name" not in note


def _change(rt: PlaybookRuntime, key: str, value: str) -> None:
    rt.log.append(
        SlotWriteEvent(
            key=key, value=value, status="provisional", by="director", correction=True
        )
    )


@pytest.mark.parametrize(
    "line, step",
    [
        ("Thanks, Asha. Shall I book it?", "collect"),  # which day?
        ("Will you need parking?", "collect"),
        ("Asha, on the fifth of January, right?", "confirm"),
        ("Asha, on the sixth of January, right?", "collect"),
    ],
)
async def test_an_unprompted_read_back_has_to_name_the_details(
    line: str, step: str
) -> None:
    rt, _ = _rt(YAML, [_said("b.confirm")], http=Http(), intercept_llm=Judge(YES))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", "provisional")
    _speak(rt, line)
    await rt.on_user_text("yes, that's right")
    assert _status(rt, "date") == ("confirmed" if step == "confirm" else "provisional")


@pytest.mark.parametrize("step", ["collect", "confirm"])
async def test_a_yes_with_a_date_that_cannot_be_read_settles_nothing(
    step: str,
) -> None:
    """5 January 2027 is a Tuesday: do they mean Monday the 4th?"""
    http = Http()
    monday = _said("b.confirm", date="Monday, January 5th 2027")
    rt, _ = _rt(YAML, [monday], http=http, intercept_llm=Judge(YES))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", "provisional")
    if step == "confirm":
        await rt.redirect("b.confirm", "go")
    _speak(rt, ASK)
    await rt.on_user_text("yes, Monday the 5th")
    assert http.sent == [] and _status(rt, "date") == "provisional"
    _speak(rt, ASK)
    await rt.on_user_text("yes")  # the Director still repeats the odd date
    assert _status(rt, "date") == "confirmed"


async def test_an_unreadable_date_does_not_hide_an_opt_out() -> None:
    aside = (
        "      - {id: dnc, terminal: true, outcome: opted_out}\n"
        "interrupts:\n  - {id: stop, when: 'never call again', to: b.dnc}\n"
    )
    verdict = {
        **_said(date="Monday, January 5th 2027"),
        "interrupt": "stop",
        "match": True,
    }
    rt, http, _ = await _asked(
        YES, yaml=_swap(YAML, "tools:\n", aside + "tools:\n"), verdicts=[verdict] * 2
    )
    await rt.on_user_text("yes, Monday the 5th, and never call me again")
    assert rt.state.outcome == "opted_out" and http.sent == []


async def test_no_after_one_of_two_tools_does_not_announce_the_other() -> None:
    """The account was opened, the booking refused: "no" is not "booked"."""
    account = (
        "tools:\n  - {id: open_account, method: POST, "
        "url: 'https://api.test/account', body: {name: '{{ slots.name }}'}, "
        "tier: irreversible, requires: [name]}\n"
    )
    yaml = _swap(YAML, "tools:\n", account)
    steps = "[{tool: open_account}, {tool: create_booking}]"
    yaml = _swap(yaml, "[{tool: create_booking}]", steps)
    yaml = _swap(yaml, "id: unbooked\n        terminal: true\n", "id: unbooked\n")
    own = "        gate: hard\n" + OWN.replace(" SLOT", ", gate: hard")
    line = "        gate: hard\n        pipeline: book\n"
    yaml = _swap(yaml, line, own + "        pipeline: book\n")
    rt, http, _ = await _asked(
        YES, NO, yaml=yaml, http=Http(200, 409), verdicts=[_IDLE]
    )
    _write(rt, "diet", "vegan")
    _write(rt, "date", "2027-01-05")
    _speak(rt, ASK)
    await rt.on_user_text("yes")
    assert http.sent == ["account", "book"]
    _change(rt, "diet", "vegetarian")
    await rt.redirect("b.confirm", "again")
    for _ in range(2):
        _speak(rt, f"Vegetarian. {ASK}")
        said = await rt.on_user_text("no, forget it")
        assert "Booked for Asha." not in said
    assert http.sent == ["account", "book"]


async def test_no_to_another_day_does_not_deny_the_booking() -> None:
    route = '{when: "pipeline.ok", judge: expr, to: b.close}'
    yaml = _swap(YAML, route, '{when: "is done", judge: llm, to: b.close}')
    rt, http, _ = await _asked(YES, NO, yaml=yaml, date="confirmed")
    await rt.on_user_text("yes")
    assert http.sent == ["book"]
    await rt.redirect("b.collect", "another day")
    _change(rt, "date", "2027-01-06")
    await rt.redirect("b.confirm", "go")
    for _ in range(3):
        _speak(rt, "Asha, on 6 January. Shall I book it?")
        await rt.on_user_text("no, forget it")
    assert rt.state.checkpoint_id == "b.confirm" and http.sent == ["book"]


async def test_yes_to_shall_i_leave_it_does_not_book_a_compensable_tool() -> None:
    """No permission check guards it: the Director's exit is looked at instead."""
    yaml = _swap(DECLINE_YAML, "tier: irreversible", "tier: compensable")
    for answer, sent in ((NO, []), (YES, ["book"]), (RuntimeError("down"), ["book"])):
        rt, http, _ = await _asked(answer, yaml=yaml, verdicts=[_DECLINE])
        assert http.sent == []
        _speak(rt, "Asha, 5 January. Or shall I leave it?")
        await rt.on_user_text("yes")
        assert http.sent == sent


async def test_no_to_a_changed_own_detail_does_not_deny_the_booking() -> None:
    """The step counts the booking as due again: the text message is repeated."""
    sms = "tools:\n  - {id: sms, method: POST, url: 'https://api.test/sms'}\n"
    own = "        gate: hard\n" + OWN.replace(" SLOT", ", gate: hard")
    yaml = _swap(YAML, "        pipeline: book\n", own + "        pipeline: book\n")
    yaml = _swap(yaml, "        gate: hard\n", "")
    yaml = _swap(yaml, "tools:\n", sms)
    steps = "[{tool: create_booking}, {tool: sms}]"
    yaml = _swap(yaml, "[{tool: create_booking}]", steps)
    route = '{when: "pipeline.ok", judge: expr, to: b.close}'
    yaml = _swap(yaml, route, '{when: "is done", judge: llm, to: b.close}')
    rt, http, _ = await _asked(
        YES, YES, NO, yaml=yaml, verdicts=[_IDLE], date="confirmed"
    )
    _write(rt, "diet", "vegan")
    _speak(rt, ASK)
    await rt.on_user_text("yes")
    assert http.sent == ["book", "sms"]
    await rt.redirect("b.collect", "back")
    _change(rt, "diet", "vegetarian")
    await rt.redirect("b.confirm", "go")
    for _ in range(3):
        _speak(rt, f"Vegetarian. {ASK}")
        await rt.on_user_text("no, forget it")
    assert rt.state.checkpoint_id == "b.confirm" and http.sent == ["book", "sms"]


async def test_a_yes_that_asks_for_something_else_still_moves_the_call() -> None:
    rt, http, _ = await _asked(
        ASIDE, yaml=DECLINE_YAML, verdicts=[_DECLINE], date="confirmed"
    )
    await rt.on_user_text("okay, please call me tomorrow about it")
    assert rt.state.outcome == "declined" and http.sent == []


async def test_a_newer_line_takes_over_from_the_one_being_judged() -> None:
    class Slow(Judge):
        async def complete(self, messages, **kwargs) -> str:
            await anyio.sleep(0.03)
            return await super().complete(messages, **kwargs)

    rt, http, _ = await _asked(YES)
    rt._intercept_llm = Slow(YES)
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "yes")
        await anyio.sleep(0.01)
        _hear(rt, "no wait, stop")
    assert http.sent == []


async def test_nothing_else_of_the_step_goes_out_before_the_go_ahead() -> None:
    yaml = _swap(ON_ENTER_YAML, "[create_booking]", "[sms, create_booking]")
    yaml = _swap(
        yaml, "tools:\n", "tools:\n  - {id: sms, url: 'https://api.test/sms'}\n"
    )
    http = Http()
    rt, _ = _rt(yaml, http=http, intercept_llm=Judge(NO, YES))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == [] and len(rt._intercept_llm.seen) == 1
    _speak(rt, ASK)
    await rt.on_user_text("yes")
    assert http.sent == ["sms", "book"] and len(rt._intercept_llm.seen) == 2


async def test_a_soft_detail_given_on_the_held_step_is_kept() -> None:
    soft = "name: {type: str, required: true, gate: soft}"
    yaml = _swap(YAML, "name: {type: str, required: true}", soft)
    given = {**_said(), "slots": {"name": "Asha"}, "spans": {"name": "Asha"}}
    http = Http()
    rt, _ = _rt(yaml, [given], http=http, intercept_llm=Judge(ASIDE, YES))
    await rt.start()
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    _speak(rt, "What name is it for?")
    await rt.on_user_text("It's Asha")
    assert rt.state.slots["name"].value == "Asha" and http.sent == []
    _speak(rt, ASK)
    await rt.on_user_text("yes")
    assert http.sent == ["book"]


_BYE = """
    interrupts:
      - {id: goodbye, when: "caller says goodbye", to: b.unbooked}
"""


@pytest.mark.parametrize("answers, sent", [((ASIDE, YES), ["book"]), ((ASIDE,), [])])
async def test_goodbye_after_the_yes_books_first(answers, sent) -> None:
    bye = {**_said(), "advance": None, "interrupt": "goodbye"}
    rt, http, _ = await _asked(
        *answers, yaml=YAML + textwrap.dedent(_BYE), verdicts=[bye], date="confirmed"
    )
    await rt.on_user_text("Yes, book it. Thanks, bye!")
    assert http.sent == sent and rt.state.ended


_CHARGE = (
    "tools:\n  - {id: charge, method: POST, url: 'https://api.test/charge', "
    "tier: irreversible, requires: [name]%s}\n"
)


@pytest.mark.parametrize(
    "when, named",
    [
        ("", True),
        (", when: 'slots.pay'", False),
        (", when: 'results.look.ok'", True),
    ],
)
async def test_the_question_names_every_tool_that_will_run(when, named) -> None:
    steps = "[{tool: look}, {tool: charge}, {tool: create_booking}]"
    look = "  - {id: look, url: 'https://api.test/look', store_response_as: look}\n"
    yaml = _swap(YAML, "[{tool: create_booking}]", steps)
    yaml = _swap(yaml, "tools:\n", _CHARGE % when + look)
    rt, http, judge = await _asked(ASIDE, YES, yaml=yaml, date="confirmed")
    prompt = render_view(rt._pb, rt.state).messages[0]["content"]
    assert ("'charge', 'create_booking' yet" in prompt) == named
    assert "'create_booking' yet" in prompt and http.sent == []
    await rt.on_user_text("yes")
    assert http.sent == ["look", *(["charge"] if named else []), "book"]


class _Says:
    """A Talker that speaks slowly and asks once it is told what is missing."""

    async def stream(self, messages):
        held = "Do not perform" in messages[0]["content"]
        for word in (ASK if held else "Great, let me see to that now.").split():
            await anyio.sleep(0.005)
            yield word + " "


class _Routes:
    def __init__(self, *verdicts: dict) -> None:
        self.verdicts = list(verdicts)

    async def complete(self, messages, **kwargs) -> str:
        await anyio.sleep(0.012)
        return json.dumps(self.verdicts.pop(0))


async def test_the_caller_hears_the_question_when_entry_is_refused() -> None:
    yaml = _swap(YAML, "date: {type: date,", "date: {type: str,")
    yaml = _swap(yaml, 'goal: "Get name and date"', 'goal: "x"\n        gate: soft')
    agent = PlaybookAgent(
        Playbook.from_yaml(yaml),
        talker_llm=_Says(),
        director_llm=_Routes(_said("b.confirm")),
        http=Http(),
        intercept_llm=Judge(ASIDE),
    )
    rt = agent.runtime
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "Tuesday")
    _speak(rt, "Asha, Tuesday, right?")
    heard = "".join([c.text async for c in agent._stream_turn("Yes") if c.text])
    assert heard.strip().endswith(ASK)
    turn = [m.text for m in rt.state.transcript if m.role == "assistant"][1:]
    assert " ".join(turn) == heard.strip()  # logged as it was heard


async def test_the_booked_line_is_spoken_on_a_later_visit() -> None:
    again = {**_said("b.confirm"), "note": None}
    rt, http, _ = await _asked(ASIDE, YES, verdicts=[again], date="confirmed")
    await rt._advance("b.collect", "llm:0", [])
    said = await rt.on_user_text("yes, book it")  # agreed before the step is entered
    assert http.sent == ["book"] and "Booked for Asha." in said


_SMS = "tools:\n  - {id: sms, tier: reversible, url: 'https://api.test/sms'}\n"
SMS_YAML = _swap(
    _swap(ON_ENTER_YAML, "[create_booking]", "[sms, create_booking]"), "tools:\n", _SMS
)


async def test_a_detail_settled_by_someone_else_still_needs_the_go_ahead() -> None:
    rt, http, judge = await _asked(NO, yaml=SMS_YAML)
    _write(rt, "date", "2027-01-05")
    await rt._quiesce()
    await rt._quiesce()
    assert http.sent == [] and len(judge.seen) == 1


async def test_a_line_that_overtakes_the_check_at_entry_stops_the_step() -> None:
    class Overtaken(Judge):
        async def complete(self, messages, **kwargs) -> str:
            _hear(rt, "oh wait, stop")
            return await super().complete(messages, **kwargs)

    http = Http()
    rt, _ = _rt(SMS_YAML, [_said("b.confirm")], http=http, intercept_llm=Overtaken(YES))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_user_text("yes book it")
    assert http.sent == []


async def test_leaving_the_step_forgets_the_refusals() -> None:
    rt, _, _ = await _asked(NO, date="confirmed")
    await rt.on_user_text("not yet")
    assert rt.state.permission_refused and rt.state.refusals == 1
    await rt._advance("b.collect", "llm:0", [])
    assert not rt.state.permission_refused and rt.state.refusals == 0


async def test_an_answer_that_is_neither_yes_nor_no_counts() -> None:
    vague = {**ASIDE, "answers_permission": True}
    rt, http, _ = await _asked(vague, date="confirmed")
    await rt.on_user_text("I suppose")
    _speak(rt, ASK)
    await rt.on_user_text("maybe")
    assert rt.state.checkpoint_id == "b.unbooked" and http.sent == []


async def test_a_refusal_at_entry_is_not_asked_again_at_once() -> None:
    """A step entered by silence cannot ask, so its other tools still run."""
    policy = "\npolicies: {silence: {max_prompts: 0, then: b.confirm}}\n"
    http, judge = Http(), Judge(NO, YES)
    rt, _ = _rt(SMS_YAML + policy, http=http, intercept_llm=judge)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    _hear(rt, "no, do not book yet")
    await rt.on_external(ExternalEvent(kind="silence", name="user_silence"))
    assert "book" not in http.sent and len(judge.seen) == 1


# -- one go-ahead, one attempt, these details --------------------------------


async def test_a_refused_booking_needs_a_new_go_ahead() -> None:
    rt, http, judge = await _asked(YES, yaml=RETRY_YAML, http=Http(409, 409, 409))
    await rt.on_user_text("yes")
    tried = len(http.sent)
    assert rt.state.checkpoint_id == "b.collect" and tried >= 2
    asked = len(judge.seen)
    await rt.redirect("b.confirm", "try again")
    assert len(http.sent) == tried and len(judge.seen) == asked  # nothing to judge
    _speak(rt, ASK)
    await rt.on_user_text("yes, try again")
    assert len(http.sent) == tried + 1
    assert judge.seen[-1].index("used up") < judge.seen[-1].index("try again")


@pytest.mark.parametrize(
    "tool, date, sent",
    [
        ("create_booking", "2027-01-05", ["book"]),
        ("create_booking", "2027-01-06", []),
        ("another_tool", "2027-01-05", []),
    ],
)
async def test_go_ahead_covers_this_tool_with_these_details(
    tool: str, date: str, sent: list[str]
) -> None:
    rt, http, _ = await _asked(NO)
    rt.log.append(
        PermissionEvent(
            tools=[tool], details={"name": "Asha", "date": "2027-01-05"}, granted=True
        )
    )
    _write(rt, "date", date)
    await rt._quiesce()
    assert http.sent == sent


async def test_go_ahead_survives_a_restored_session() -> None:
    rt, _, _ = await _asked(NO)
    await rt.on_user_text("hm")
    log = EventLog()
    for e in rt.log.events:
        data = {**e.model_dump(mode="json"), "version": 0}
        log.append(type(e).model_validate(data))
    again = ConversationState.fold(log)
    assert again.permission_refused == rt.state.permission_refused
    assert again.refusals == rt.state.refusals


async def test_a_go_ahead_ends_with_the_attempt_or_the_turn() -> None:
    def permitted() -> list[str]:
        return rt.state.permission.tools if rt.state.permission else []

    rt, _, _ = await _asked(NO)
    given = PermissionEvent(tools=["create_booking"], details={}, granted=True)
    rt.log.append(given)
    assert permitted() == ["create_booking"]
    rt.log.append(ToolCallEvent(tool="create_booking"))
    assert permitted() == []
    rt.log.append(given.model_copy(update={"version": 0}))
    _hear(rt, "no, do not try again")
    assert permitted() == []


async def test_no_while_an_earlier_tool_runs_stops_the_booking() -> None:
    yaml = _swap(ON_ENTER_YAML, "[create_booking]", "[sms, create_booking]")
    sms = "tools:\n  - {id: sms, tier: reversible, url: 'https://api.test/sms'}\n"

    class SlowSms(Http):
        async def __call__(self, **kwargs):
            if kwargs["url"].endswith("sms"):
                await anyio.sleep(0.03)
            return await super().__call__(**kwargs)

    http = SlowSms()
    rt, _, _ = await _asked(YES, NO, yaml=_swap(yaml, "tools:\n", sms), http=http)
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "yes")
        await anyio.sleep(0.01)
        tg.start_soon(rt.on_user_text, "no wait, do not book it")
    assert http.sent == ["sms"]


async def test_details_changed_while_the_model_judges_are_not_agreed_to() -> None:
    class Moves(Judge):
        async def complete(self, messages, **kwargs) -> str:
            if len(self.seen) == 1:
                _write(rt, "date", "2027-01-06")
            return await super().complete(messages, **kwargs)

    rt, http, _ = await _asked(ASIDE, date="confirmed")
    rt._intercept_llm = Moves(YES)
    rt._intercept_llm.seen = ["entry"]
    await rt.on_user_text("yes")
    assert http.sent == []


# -- a webhook cannot ask ----------------------------------------------------


async def test_a_go_ahead_to_book_does_not_cover_booking_it_again() -> None:
    yaml = _swap(
        _cancellable(),
        "undo, steps: [{tool: cancel}]",
        "undo, steps: [{tool: cancel}, {tool: create_booking}]",
    )
    rt, http = _rt(yaml, http=Http(), intercept_llm=Judge(YES))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    _hear(rt, "yes, book it")
    await rt.on_external(PAID)
    await rt.on_external(OFF)
    assert http.sent == ["book"]
    _hear(rt, "yes, cancel it and book it afresh")
    await rt.on_external(OFF.model_copy())
    assert http.sent == ["book", "cancel", "book"]


_NEVER_ASKED = {**YES, "answers_permission": False}


@pytest.mark.parametrize(
    "answer, sent", [(YES, ["book"]), (NO, []), (_NEVER_ASKED, [])]
)
async def test_webhook_needs_an_earlier_go_ahead(answer, sent: list[str]) -> None:
    rt, http, _ = await _asked(answer)
    await rt._advance("b.collect", "llm:0", [])
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    assert http.sent == sent and not rt.state.permission_refused


async def test_webhook_looks_again_when_the_caller_speaks_meanwhile() -> None:
    class Cut(Judge):
        async def complete(self, messages, **kwargs) -> str:
            if not self.seen:
                _hear(rt, "actually, stop")
            return await super().complete(messages, **kwargs)

    rt, http, _ = await _asked(YES)
    await rt._advance("b.collect", "llm:0", [])
    _write(rt, "date", "2027-01-05")
    rt._intercept_llm = judge = Cut(YES, NO)
    await rt.on_external(PAID)
    assert http.sent == [] and "actually, stop" in judge.seen[-1]


@pytest.mark.parametrize("answer, sent", [(NO, ["look"]), (YES, ["look", "book"])])
async def test_webhook_asks_again_when_they_speak_during_its_lookup(
    answer, sent: list[str]
) -> None:
    class Looks(Http):
        async def __call__(self, *, url, **request):
            if url.endswith("look"):
                rt.log.append(UtteranceEvent(role="user", text="about that"))
            return await super().__call__(url=url, **request)

    steps = "[{tool: look}, {tool: create_booking}]"
    yaml = _swap(YAML, "[{tool: create_booking}]", steps)
    look = "tools:\n  - {id: look, url: 'https://api.test/look'}\n"
    yaml = _swap(yaml, "tools:\n", look)
    http, judge = Looks(), Judge(YES, answer)
    rt, _ = _rt(yaml, http=http, intercept_llm=judge)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    _speak(rt, ASK)
    rt.log.append(UtteranceEvent(role="user", text="yes"))
    await rt.on_external(PAID)
    assert http.sent == sent and len(judge.seen) == 2


async def test_webhook_asks_about_a_tool_that_became_ready_meanwhile() -> None:
    class Settles(Judge):
        async def complete(self, messages, **kwargs) -> str:
            _write(rt, "date", "2027-01-05")
            return await super().complete(messages, **kwargs)

    steps = "[{tool: charge}, {tool: create_booking}]"
    yaml = _swap(YAML, "[{tool: create_booking}]", steps)
    http, judge = Http(), Settles(YES, NO)
    yaml = _swap(yaml, "tools:\n", _CHARGE % "")
    rt, _ = _rt(yaml, http=http, intercept_llm=judge)
    await rt.start()
    _write(rt, "name", "Asha")
    _speak(rt, "Shall I charge the deposit?")
    rt.log.append(UtteranceEvent(role="user", text="yes"))
    await rt.on_external(PAID)
    assert http.sent == [] and len(judge.seen) == 2


async def test_silence_does_not_book() -> None:
    rt, http, _ = await _asked(NO)
    _write(rt, "date", "2027-01-05")
    await rt.on_external(ExternalEvent(kind="silence", name="user_silence"))
    assert http.sent == []


# -- a "no" lasts, and what was done is not denied --------------------------


async def test_okay_to_a_question_nobody_heard_is_no_go_ahead() -> None:
    """The transcript shows the question; the playback was cut before it."""
    rt, http, _ = await _asked(ASIDE, WAIT, YES, date="confirmed")
    await rt.on_user_text("no wait")
    _speak(rt, f"Of course. {ASK}")
    said = rt.log.events[-1].version
    cut = f"Of course. {ASK} [interrupted by caller]"
    rt.log.append(
        SpeechCorrectionEvent(
            utterance_version=said, heard_text=cut, prefix_known=False
        )
    )
    await rt.on_user_text("okay")
    assert http.sent == []
    _speak(rt, ASK)
    await rt.on_user_text("okay")
    assert http.sent == ["book"]


@pytest.mark.parametrize("before", [[], ["hmm, wait"]])
async def test_no_to_the_booking_also_stops_a_later_step(before: list[str]) -> None:
    later = (
        "      - id: later\n        goal: 'Offer to call back'\n"
        "        on_enter: [reserve]\n"
    )
    reserve = (
        "tools:\n  - {id: reserve, method: POST, url: 'https://api.test/reserve', "
        "tier: compensable, requires: [name, date]}\n"
    )
    route = '          - {when: "pipeline.ok", judge: expr, to: b.close}\n'
    off = '          - {when: "not today", judge: llm, to: b.later}\n'
    yaml = _swap(YAML, route, route + off)
    yaml = _swap(yaml, "tools:\n", later + reserve)
    verdicts = [*(_said() for _ in before), _said("b.later"), _said()]
    rt, http, _ = await _asked(WAIT, yaml=yaml, verdicts=verdicts, date="confirmed")
    for line in before:
        await rt.on_user_text(line)
        _speak(rt, ASK)
    await rt.on_user_text("no, stop, do not do anything today")
    assert rt.state.checkpoint_id == "b.later" and http.sent == []
    _speak(rt, "Shall I just reserve the 5th for Asha?")
    await rt.on_user_text("yes")
    assert http.sent == ["reserve"]


async def test_no_to_a_side_question_goes_back_to_the_step_it_left() -> None:
    aside = (
        "interrupts:\n"
        "  - {id: book, when: 'asks to book', to: b.confirm, resume: true}\n"
    )
    yaml = _swap(YAML, "tools:\n", aside + "tools:\n")
    asks = {**_said(), "interrupt": "book"}
    rt, http = _rt(yaml, [asks, _said()], http=Http(), intercept_llm=Judge(NO))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_user_text("can you book it?")
    assert rt.state.checkpoint_id == "b.confirm"
    for line in ("no, leave it", "no, go on"):
        assert rt.state.checkpoint_id == "b.confirm"
        _speak(rt, ASK)
        await rt.on_user_text(line)
    assert rt.state.checkpoint_id == "b.collect" and http.sent == []
    assert not rt.state.ended


async def test_no_to_booking_again_does_not_deny_the_booking() -> None:
    """The plain request would be repeated too, so the step asks once more."""
    steps = "[{tool: create_booking}, {tool: sms}]"
    yaml = _swap(YAML, "[{tool: create_booking}]", steps)
    sms = "tools:\n  - {id: sms, method: POST, url: 'https://api.test/sms'}\n"
    yaml = _swap(yaml, "tools:\n", sms)
    aside = (
        "      - {id: faq, goal: 'Answer'}\n"
        "interrupts:\n  - {id: ask, when: 'asks', to: b.faq, resume: true}\n"
    )
    yaml = _swap(yaml, "tools:\n", aside + "tools:\n")
    route = '{when: "pipeline.ok", judge: expr, to: b.close}'
    yaml = _swap(yaml, route, '{when: "is done", judge: llm, to: b.close}')
    verdicts = [_said(), {**_said(), "interrupt": "ask"}, _said()]
    rt, http, _ = await _asked(
        YES, ASIDE, NO, yaml=yaml, verdicts=verdicts, date="confirmed"
    )
    await rt.on_user_text("yes")
    await rt.on_user_text("is there parking?")
    _speak(rt, "Yes, there is.")
    await rt.on_user_text("great, thanks")
    assert rt.state.checkpoint_id == "b.confirm" and http.sent == ["book", "sms"]
    for line in ("no, you just booked it", "no, it is booked already"):
        _speak(rt, ASK)
        await rt.on_user_text(line)
        assert rt.state.checkpoint_id == "b.confirm" and not rt.state.steering_note
    assert http.sent == ["book", "sms"]


async def test_a_booking_the_webhook_made_is_no_longer_asked_about() -> None:
    yaml = _swap(ON_ENTER_YAML, 'say_verbatim: "Booked for {{ slots.name }}."', "")
    route = '{when: "results.booking.ok", judge: expr, to: b.close}'
    yaml = _swap(yaml, route, '{when: "is done", judge: llm, to: b.close}')
    rt, http, _ = await _asked(ASIDE, YES, yaml=yaml, date="confirmed")
    rt.log.append(UtteranceEvent(role="user", text="book me in, I am paying now"))
    await rt.redirect("b.confirm", "again")
    assert http.sent == [] and "'create_booking' yet" in rt.state.steering_note
    await rt.on_external(PAID)
    assert http.sent == ["book"] and not rt.state.steering_note


async def test_a_date_changed_while_it_is_sent_is_not_reported_as_unbooked() -> None:
    class Slow(Http):
        async def __call__(self, **request):
            answer = await super().__call__(**request)
            await anyio.sleep(0.03)
            return answer

    pb = Playbook.load("examples/playbooks/booking.yaml")
    http = Slow()
    changed = {**_said(), "slots": {"date": "2027-01-06"}}
    changed["spans"] = changed["slots"]
    rt = PlaybookRuntime(
        pb, _Routes(_said(), changed), http, intercept_llm=Judge(ASIDE, YES)
    )
    await rt.start()
    for key, value in (("name", "Asha"), ("service", "massage")):
        _write(rt, key, value)
    _write(rt, "date", "2027-01-05")
    await rt.redirect("booking.confirm", "go")
    _speak(rt, "Massage for Asha on 5 January. Shall I book it?")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "yes")
        await anyio.sleep(0.025)
        assert len(http.sent) == 1
        tg.start_soon(rt.on_user_text, "sorry, make it 2027-01-06")
    said = " ".join(m.text for m in rt.state.transcript if m.role == "assistant")
    assert "couldn't confirm" in said and "Nothing has been booked" not in said
    assert "result unknown" in rt.state.slot_value("error_context")


@pytest.mark.parametrize(
    "line, outcome, sent",
    [
        ("yes, book it, but never call me again", "opted_out", []),
        ("yes, book it, bye", "booked", ["book"]),
    ],
)
async def test_an_opt_out_that_mentions_goodbyes_is_not_dropped(
    line: str, outcome: str, sent: list[str]
) -> None:
    removed = "      - {id: removed, terminal: true, outcome: opted_out}\n"
    interrupts = (
        "interrupts:\n"
        "  - {id: goodbye, when: 'says goodbye', to: b.close}\n"
        "  - {id: opt_out, when: 'no more calls, not just a goodbye', to: b.removed}\n"
    )
    yaml = _swap(YAML, "tools:\n", removed + interrupts + "tools:\n")
    verdict = {
        **_said(),
        "interrupt": "goodbye" if sent else "opt_out",
        "goodbye": True,  # what the check on a call-ending interrupt answers
        "match": True,
    }
    rt, http, _ = await _asked(
        ASIDE, YES, yaml=yaml, verdicts=[verdict] * 3, date="confirmed"
    )
    await rt.on_user_text(line)
    assert rt.state.outcome == outcome and http.sent == sent


async def test_a_spent_budget_does_not_deny_the_booking() -> None:
    route = '{when: "pipeline.ok", judge: expr, to: b.close}'
    yaml = _swap(YAML, route, '{when: "is done", judge: llm, to: b.close}')
    yaml = _swap(yaml, "gate: hard\n", "gate: hard\n        turn_budget: 1\n")
    rt, http, _ = await _asked(YES, yaml=yaml, date="confirmed")
    for line in ("yes", "is there parking?", "and a shower?", "and towels?"):
        await rt.on_user_text(line)
    visited = [e.to_checkpoint for e in rt.log.events if isinstance(e, AdvanceEvent)]
    assert http.sent == ["book"] and "b.unbooked" not in visited
    assert rt.state.outcome == "booked"


async def test_a_spent_budget_waits_for_the_request_on_its_way() -> None:
    class Slow(Http):
        async def __call__(self, **request):
            await anyio.sleep(0.03)
            return await super().__call__(**request)

    yaml = _swap(YAML, "gate: hard\n", "gate: hard\n        turn_budget: 1\n")
    http = Slow()
    asides = [ASIDE] * 3  # on entry, then once per line
    rt, _, _ = await _asked(*asides, YES, yaml=yaml, http=http, date="confirmed")
    for line in ("hello?", "one moment"):
        await rt.on_user_text(line)
        _speak(rt, ASK)
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "yes")
        await anyio.sleep(0.01)
        tg.start_soon(rt.on_user_text, "hello, are you there?")
    assert http.sent == ["book"] and rt.state.outcome == "booked"


# -- load-time checks --------------------------------------------------------


def test_irreversible_tool_must_list_its_details() -> None:
    with pytest.raises(ValueError, match="'create_booking' is irreversible: list"):
        Playbook.from_yaml(_swap(YAML, "    requires: [name, date]\n", ""))


@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
def test_step_with_an_irreversible_tool_must_say_what_if_it_fails(yaml: str) -> None:
    with pytest.raises(ValueError, match="b.confirm runs .*`on_failure`"):
        Playbook.from_yaml(_swap(yaml, "        on_failure: b.unbooked\n", ""))


def test_irreversible_tool_runs_from_one_place_in_a_step() -> None:
    both = "on_enter: [create_booking]\n        pipeline: book\n"
    with pytest.raises(ValueError, match="b.confirm runs .* twice"):
        Playbook.from_yaml(_swap(YAML, "pipeline: book\n", both))


def test_a_strict_step_cannot_ask_so_it_runs_no_irreversible_tool() -> None:
    strict = "gate: hard\n        strict: true\n"
    with pytest.raises(ValueError, match="b.confirm runs .* `strict`"):
        Playbook.from_yaml(_swap(YAML, "gate: hard\n", strict))


def test_example_says_whether_anything_may_have_been_booked() -> None:
    pb = Playbook.load("examples/playbooks/booking.yaml")
    line = pb.checkpoint(pb.checkpoint("booking.confirm").on_failure).say_verbatim
    rt, _ = _rt(YAML)
    assert "Nothing has been booked" in render_template(line, pb, rt.state)
    _write(rt, "error_context", "book_appointment:create_booking: result unknown")
    assert "couldn't confirm" in render_template(line, pb, rt.state)
