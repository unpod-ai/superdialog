"""An irreversible tool is sent only on the caller's go-ahead for its details."""

import json

import anyio
import pytest

from superdialog.playbook.events import (
    EventLog,
    ExternalEvent,
    PermissionEvent,
)
from superdialog.playbook.models import Playbook
from superdialog.playbook.render import render_template, render_view
from superdialog.playbook.state import ConversationState
from tests.playbook.test_send_once import PAID, RETRY_YAML, Http, _no_backoff
from tests.playbook.test_tool_requires import (
    _DECLINE,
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
NO = {"answers_permission": True, "agrees": False, "changes_or_stops": True}
ASIDE = {"answers_permission": False, "agrees": False, "changes_or_stops": False}
CHANGE = {"answers_permission": True, "agrees": True, "changes_or_stops": True}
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
    _write(rt, "date", "2027-01-05")  # settled some other way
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


@pytest.mark.parametrize("answer", [ASIDE, CHANGE])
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


async def test_caller_can_leave_after_a_refusal() -> None:
    rt, http, _ = await _asked(NO, yaml=DECLINE_YAML, verdicts=[_said(), _DECLINE])
    await rt.on_user_text("not yet")
    await rt.on_user_text("no, leave it")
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


# -- a webhook cannot ask ----------------------------------------------------


@pytest.mark.parametrize("answer, sent", [(YES, ["book"]), (NO, [])])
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


async def test_silence_does_not_book() -> None:
    rt, http, _ = await _asked(NO)
    _write(rt, "date", "2027-01-05")
    await rt.on_external(ExternalEvent(kind="silence", name="user_silence"))
    assert http.sent == []


# -- load-time checks --------------------------------------------------------


def test_irreversible_tool_must_list_its_details() -> None:
    with pytest.raises(ValueError, match="'create_booking' is irreversible: list"):
        Playbook.from_yaml(_swap(YAML, "    requires: [name, date]\n", ""))


@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
def test_step_with_an_irreversible_tool_must_say_what_if_it_fails(yaml: str) -> None:
    with pytest.raises(ValueError, match="b.confirm runs .*`on_failure`"):
        Playbook.from_yaml(_swap(yaml, "        on_failure: b.unbooked\n", ""))


def test_example_says_whether_anything_may_have_been_booked() -> None:
    pb = Playbook.load("examples/playbooks/booking.yaml")
    line = pb.checkpoint(pb.checkpoint("booking.confirm").on_failure).say_verbatim
    rt, _ = _rt(YAML)
    assert "Nothing has been booked" in render_template(line, pb, rt.state)
    _write(rt, "error_context", "book_appointment:create_booking: result unknown")
    assert "couldn't confirm" in render_template(line, pb, rt.state)
