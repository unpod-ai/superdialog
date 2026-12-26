"""A step whose tool did not go through never leads to "you're booked".

Regression: a spent turn budget moved a blocked or failed booking on to the next
step in order, which was the success one: outcome "booked", nothing sent.
"""

import pytest

from superdialog.playbook.agent import PlaybookAgent
from superdialog.playbook.events import DegradedEvent
from superdialog.playbook.models import Playbook
from superdialog.playbook.render import render_view
from tests.playbook.test_intercept import _AllowLLM
from tests.playbook.test_replay import SequencedLLM
from tests.playbook.test_send_once import PAID, Http, _booking, _with_failure_step
from tests.playbook.test_tool_requires import (
    _IDLE,
    ON_ENTER_YAML,
    TERMINAL_YAML,
    YAML,
    _blocked_on_date,
    _hear,
    _rt,
    _swap,
    _write,
)

BUDGET = ("        gate: hard\n", "        gate: hard\n        turn_budget: 1\n")


TALKS = ("id: unbooked\n        terminal: true\n", "id: unbooked\n")


def _said(rt) -> str:
    return " ".join(m.text for m in rt.state.transcript if m.role == "assistant")


@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
async def test_spent_budget_does_not_turn_a_blocked_booking_into_success(yaml) -> None:
    rt, http = await _blocked_on_date(_swap(yaml, *BUDGET), [_IDLE])
    for _ in range(4):
        assert not rt.state.ended
        await rt.on_user_text("hmm")
    assert http.calls == [] and rt.state.ended
    assert rt.state.outcome is None and _said(rt) == ""


@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
@pytest.mark.parametrize("answer", [409, 504])
async def test_spent_budget_after_a_failed_booking(yaml: str, answer: int) -> None:
    rt, http = await _booking(_swap(yaml, *BUDGET), Http(answer))
    for _ in range(4):
        await rt.on_user_text("hmm")
    assert http.sent == ["book"] and rt.state.ended
    assert rt.state.outcome is None and _said(rt) == ""


async def test_spent_budget_still_moves_an_ordinary_step_on() -> None:
    yaml = _swap(
        YAML, 'goal: "Get name and date"\n', 'goal: "Get"\n        turn_budget: 1\n'
    )
    rt, _ = _rt(yaml)
    await rt.start()
    for _ in range(4):
        await rt.on_user_text("hmm")
    assert rt.state.checkpoint_id == "b.confirm" and not rt.state.ended


@pytest.mark.parametrize("answer", [409, 504])
@pytest.mark.parametrize("on_failure", [True, False])
async def test_terminal_step_does_not_announce_a_failed_booking(
    answer: int, on_failure: bool
) -> None:
    yaml = _with_failure_step(TERMINAL_YAML) if on_failure else TERMINAL_YAML
    rt, http = await _booking(yaml, Http(answer))
    assert http.sent == ["book"] and rt.state.ended
    assert rt.state.outcome == ("unconfirmed" if on_failure else None)
    assert "Booked" not in _said(rt)


async def test_two_failing_terminal_steps_do_not_loop_forever() -> None:
    yaml = _swap(_with_failure_step(TERMINAL_YAML), "b.unbooked", "b.confirm")
    rt, http = await _booking(yaml, Http(504))
    assert http.sent == ["book"]


@pytest.mark.parametrize("answer, claim", [(409, "was NOT done"), (504, "may or may")])
@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
async def test_talker_does_not_read_the_success_script_after_a_failure(
    yaml: str, answer: int, claim: str
) -> None:
    yaml = _swap(yaml, *TALKS)  # the `on_failure` step

    class Talk:
        async def stream(self, messages, **kwargs):
            assert claim in messages[0]["content"]
            yield "One moment."

    agent = PlaybookAgent(
        Playbook.from_yaml(yaml),
        talker_llm=Talk(),
        director_llm=SequencedLLM([_IDLE]),
        intercept_llm=_AllowLLM(allow=True),
        http=Http(answer),
    )
    rt = agent.runtime
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    turn = await agent.turn("so, is it booked?")
    assert turn.text == "One moment."


async def test_success_is_still_announced() -> None:
    rt, _ = await _booking(TERMINAL_YAML)
    assert rt.state.outcome == "booked" and "Booked for Asha." in _said(rt)
    rt, _ = await _booking(ON_ENTER_YAML)
    assert rt.state.outcome == "booked"
    assert "NOT done" not in render_view(rt._pb, rt.state).messages[0]["content"]


# -- each tool answers for itself --------------------------------------------


def _prompt(rt) -> str:
    return render_view(rt._pb, rt.state).messages[0]["content"]


def _then(steps: str, tool: str) -> str:
    """The booking pipeline with ``tool`` added; ``steps`` is its new order."""
    yaml = _swap(YAML, "[{tool: create_booking}]", steps)
    return _swap(yaml, "tools:\n", f"tools:\n  - {tool}\n")


SMS = "{id: sms, method: POST, url: 'https://api.test/sms'}"
CHARGE = (
    "{id: charge, method: POST, url: 'https://api.test/charge', "
    "tier: irreversible, requires: [name]}"
)


async def test_a_failed_message_does_not_deny_the_booking() -> None:
    yaml = _then("[{tool: create_booking}, {tool: sms}]", SMS)
    rt, http = await _booking(yaml, Http(200, 500))
    assert http.sent == ["book", "sms"]
    assert "NOT done" not in _prompt(rt) and "Booked" not in _said(rt)


async def test_a_charge_that_went_through_is_not_denied() -> None:
    yaml = _then("[{tool: charge}, {tool: create_booking}]", CHARGE)
    rt, http = await _booking(yaml, Http(200, 409))
    assert http.sent == ["charge", "book"]
    assert "'create_booking' was NOT done" in _prompt(rt)
    assert "'charge'" not in _prompt(rt)


async def test_a_webhook_can_still_make_the_booking_that_failed() -> None:
    rt, http = await _booking(_swap(YAML, *TALKS), Http(409))
    assert "NOT done" in _prompt(rt)
    _hear(rt, "please try again")
    await rt.on_external(PAID)
    assert http.sent == ["book", "book"] and "NOT done" not in _prompt(rt)


async def test_an_unknown_booking_is_remembered_after_another_one_failed() -> None:
    rt, http = await _booking(_swap(YAML, *TALKS), Http(504, 409))
    _write(rt, "date", "2027-01-06")
    _hear(rt, "yes, the 6th then")
    await rt.on_external(PAID)
    assert http.sent == ["book", "book"]
    assert (
        "No answer came back to 'create_booking' (name: Asha, date: 2027-01-05)"
        in _prompt(rt)
    )


@pytest.mark.parametrize("answer", [409, 504])
async def test_last_line_of_the_call_still_knows_it_failed(answer: int) -> None:
    rt, _ = await _booking(TERMINAL_YAML, Http(answer))
    assert rt.state.ended
    assert ("NOT done" if answer == 409 else "Result unknown") in _prompt(rt)


@pytest.mark.parametrize("answer", [409, 504])
@pytest.mark.parametrize("on_failure", [True, False])
@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
async def test_auto_step_does_not_move_on_after_a_failed_booking(
    yaml: str, answer: int, on_failure: bool
) -> None:
    yaml = _swap(
        yaml, "        gate: hard\n", "        gate: hard\n        auto: true\n"
    )
    if on_failure:
        yaml = _with_failure_step(yaml)
    rt, _ = await _booking(yaml, Http(answer))
    assert rt.state.ended and "Goodbye." not in _said(rt)
    assert rt.state.outcome == ("unconfirmed" if on_failure else None)


@pytest.mark.parametrize("answer", [409, 504])
async def test_a_failure_route_back_to_the_booking_ends_the_call(answer: int) -> None:
    yaml = _swap(TERMINAL_YAML, "on_failure: b.unbooked\n", "on_failure: b.collect\n")
    yaml = _swap(
        yaml,
        '{when: "agrees", judge: llm, to: b.confirm, requires: [name, date]}',
        '{when: "slots.name and slots.date", judge: expr, to: b.confirm}',
    )
    rt, http = await _booking(yaml, Http(*[answer] * 9))
    rt._intercept_llm = _AllowLLM(allow=False)
    await rt.on_user_text("so?")
    assert http.sent == ["book"]
    if answer == 504:
        assert rt.state.ended and rt.state.outcome is None
    else:  # may be tried again, once the caller says so
        assert "Shall I book it?" in _prompt(rt)
    assert not any(
        isinstance(e, DegradedEvent) and "exhaustion" in e.detail for e in rt.log.events
    )


async def test_a_failed_compensable_tool_leaves_the_goodbye_alone() -> None:
    yaml = _swap(TERMINAL_YAML, "tier: irreversible", "tier: compensable")
    rt, _ = await _booking(yaml, Http(500))
    assert rt.state.outcome == "booked" and "Booked for Asha." in _said(rt)


BACK = '{when: "slots.name and slots.date", judge: expr, to: b.confirm}'


@pytest.mark.parametrize("auto, answer", [(True, 409), (True, 504), (False, 504)])
async def test_on_failure_and_its_way_back_do_not_loop(auto: bool, answer: int) -> None:
    more = "on_failure: b.collect\n" + "        auto: true\n" * auto
    yaml = _swap(ON_ENTER_YAML, "on_failure: b.unbooked\n", more)
    yaml = _swap(
        yaml,
        '{when: "agrees", judge: llm, to: b.confirm, requires: [name, date]}',
        BACK,
    )
    rt, http = await _booking(yaml, Http(*[answer] * 9))
    assert http.sent == ["book"]
    assert rt.state.ended == (auto and answer == 504)  # a 409 may be tried again
    assert not any(
        isinstance(e, DegradedEvent) and "exhaustion" in e.detail for e in rt.log.events
    )


async def test_a_booking_made_on_an_earlier_visit_is_not_denied() -> None:
    check = "{id: check, method: GET, url: 'https://api.test/check'}"
    yaml = _then("[{tool: check}, {tool: create_booking}]", check)
    yaml = _swap(yaml, '"pipeline.ok"', '"pipeline.ok and slots.done"')
    rt, http = await _booking(yaml, Http(200, 200, 500))
    await rt._advance("b.collect", "llm:0", [])
    await rt.redirect("b.confirm", "back")
    assert http.sent == ["check", "book", "check"]
    assert "NOT done" not in _prompt(rt)


@pytest.mark.parametrize("tier, ends", [("irreversible", True), ("compensable", False)])
async def test_spent_budget_with_an_unsent_tool(tier: str, ends: bool) -> None:
    yaml = _swap(YAML, "tier: irreversible", f"tier: {tier}")
    yaml = _swap(yaml, "        gate: hard\n", "        turn_budget: 1\n")
    if not ends:
        yaml = _swap(yaml, "        on_failure: b.unbooked\n", "")
    http = Http()
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    await rt.redirect("b.confirm", "go")
    for _ in range(4):
        await rt.on_user_text("hmm")
    assert http.sent == [] and rt.state.ended
    assert rt.state.outcome == (None if ends else "booked")


class Meanwhile(Http):
    """The caller names another day while the booking is out."""

    async def __call__(self, **request):
        _write(self.rt, "date", "2027-01-06")
        return await super().__call__(**request)


async def test_a_day_named_while_the_booking_is_out_is_not_announced() -> None:
    yaml = _swap(ON_ENTER_YAML, '"results.booking.ok"', '"results.booking"')
    http = Meanwhile()
    rt, _ = _rt(yaml, http=http)
    http.rt = rt
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["book"]
    assert "Booked" not in _said(rt)
    assert "'create_booking' (name: Asha, date: 2027-01-05)" in _prompt(rt)


async def test_a_booking_the_webhook_made_is_not_denied_on_entry() -> None:
    yaml = _swap(ON_ENTER_YAML, '"results.booking.ok"', '"slots.nothing"')
    rt, http = await _booking(yaml, Http(409, 200))
    assert "NOT done" in _prompt(rt)
    _hear(rt, "please try again")
    await rt.on_external(PAID)
    assert http.sent == ["book", "book"] and "NOT done" not in _prompt(rt)
