"""A step whose tool did not go through never leads to "you're booked".

Regression: a spent turn budget moved a blocked or failed booking on to the next
step in order, which was the success one: outcome "booked", nothing sent.
"""

import pytest

from superdialog.playbook.agent import PlaybookAgent
from superdialog.playbook.models import Playbook
from superdialog.playbook.render import render_view
from tests.playbook.test_replay import SequencedLLM
from tests.playbook.test_send_once import Http, _booking, _with_failure_step
from tests.playbook.test_tool_requires import (
    _IDLE,
    ON_ENTER_YAML,
    TERMINAL_YAML,
    YAML,
    _blocked_on_date,
    _rt,
    _swap,
    _write,
)

BUDGET = ("        gate: hard\n", "        gate: hard\n        turn_budget: 1\n")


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
    yaml = _swap(_with_failure_step(TERMINAL_YAML), "b.sorry", "b.confirm")
    rt, http = await _booking(yaml, Http(504))
    assert http.sent == ["book"]


@pytest.mark.parametrize("answer, claim", [(409, "was NOT done"), (504, "may or may")])
@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
async def test_talker_does_not_read_the_success_script_after_a_failure(
    yaml: str, answer: int, claim: str
) -> None:
    class Talk:
        async def stream(self, messages, **kwargs):
            assert claim in messages[0]["content"]
            yield "One moment."

    agent = PlaybookAgent(
        Playbook.from_yaml(yaml),
        talker_llm=Talk(),
        director_llm=SequencedLLM([_IDLE]),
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
