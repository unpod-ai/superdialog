"""A guarded tool when an answer comes in pieces, is cut off, or overlaps a request.

Regression: merging the split-answer rewind and the second line spoken after an
advance let "No, I am not interested." + "Okay, thank you." book, and a "yes" to
a read-back the caller never heard. Turns go through ``PlaybookAgent``, as a
host drives them.
"""

import asyncio
import json
import time
from pathlib import Path

import anyio
import pytest

from superdialog.playbook import runtime as runtime_mod
from superdialog.playbook.agent import PlaybookAgent, _TurnMark
from superdialog.playbook.events import (
    AgreementEvent,
    DegradedEvent,
    ExternalEvent,
    SlotWriteEvent,
    SteeringNoteEvent,
    UtteranceEvent,
)
from superdialog.playbook.holds import agrees, awaits_yes
from superdialog.playbook.models import Playbook
from superdialog.playbook.replay import replay
from superdialog.playbook.runtime import PlaybookRuntime
from superdialog.playbook.supervisor import Supervisor, SupervisorDecision
from superdialog.playbook.talker import RECOVERY_LINE
from tests.playbook.test_tool_requires import (
    HANDLER_ONLY,
    ON_ENTER_YAML,
    YAML,
    _bare,
    _plain,
    _rt,
    _said,
    _speak,
    _swap,
    _write,
)

pytestmark = pytest.mark.usefixtures("allow_permission")

_LOOK_TOOL = "tools:\n  - {id: look, url: 'https://api.test/look'}\n"
_LOOK_FIRST = _swap(
    _swap(YAML, "tools:\n", _LOOK_TOOL),
    "[{tool: create_booking}]",
    "[{tool: look}, {tool: create_booking}]",
)
_LOOK_ON_ENTER = _swap(
    _swap(ON_ENTER_YAML, "tools:\n", _LOOK_TOOL),
    "[create_booking]\n",
    "[look, create_booking]\n",
)
_DAY = "2027-01-05"
_ONCE = "    run_once: true\n    tier: irreversible\n"
_ROUTED = """
initial: b.offer
journeys:
  b:
    checkpoints:
      - id: offer
        goal: "Offer"
        advance_when: [{when: "declines", judge: llm, to: b.objection}]
      - id: objection
        goal: "Ask why"
        on_enter: [look]
        advance_when: [{when: "declines again", judge: llm, to: b.bye}]
      - id: confirm
        goal: "Book"
        pipeline: go
        on_failure: b.bye
        slots: {date: {type: date}}
      - {id: bye, say_verbatim: "Goodbye.", terminal: true, outcome: refused}
tools:
  - {id: look, url: 'https://api.test/look'}
  - id: book
    method: POST
    url: 'https://api.test/book'
    body: {date: '{{ slots.date }}'}
    tier: irreversible
    requires: [date]
pipelines: [{id: go, steps: [{tool: book}]}]
"""
_REFUSE = '          - {when: "caller refuses", judge: llm, to: b.collect}\n'


def _refusable(yaml: str) -> str:
    rule = "judge: expr, to: b.close}\n"
    return _swap(yaml, rule, rule + _REFUSE)


class _Director:
    """The verdict on the caller's last line (on one step), after a delay."""

    def __init__(self, verdicts: dict, delays: dict | None = None) -> None:
        self.verdicts, self.delays = verdicts, delays or {}
        self.runtime: PlaybookRuntime | None = None

    async def complete(self, messages, **kwargs) -> str:
        assert self.runtime is not None
        said = messages[-1]["content"].splitlines()  # the transcript it is shown
        last = [s for s in said if s.startswith("user: ")][-1].removeprefix("user: ")
        step = self.runtime.state.checkpoint_id
        await anyio.sleep(self.delays.get(last, 0))
        verdict = self.verdicts.get(last, _said())
        return json.dumps(self.verdicts.get((step, last), verdict))


class _Talker:
    """Speaks ``tokens`` after ``delay``; an exception among them is raised."""

    def __init__(self, *tokens, delay: float = 0.0) -> None:
        self.tokens, self.delay = tokens, delay

    async def stream(self, messages, **kwargs):
        await anyio.sleep(self.delay)
        for token in self.tokens:
            if isinstance(token, Exception):
                raise token
            yield token


class _Http:
    """Records (tool, date); ``during`` runs inside the request named in it."""

    def __init__(self, delay: float = 0.0, during=None, status=None) -> None:
        self.sent: list[tuple[str, str | None]] = []
        self.delay, self.during, self.status = delay, during or {}, status or {}

    async def __call__(self, *, url: str, body=None, **kwargs):
        name = url.rsplit("/", 1)[1]
        self.sent.append((name, (body or {}).get("date")))
        if name in self.during:
            await self.during.pop(name)()
        await anyio.sleep(self.delay)
        statuses = self.status.get(name, [200])
        return statuses.pop(0) if len(statuses) > 1 else statuses[0], {"id": "x"}


async def _agent(
    yaml: str = YAML,
    verdicts: dict | None = None,
    delays: dict | None = None,
    http: _Http | None = None,
    held: bool = True,
) -> tuple[PlaybookAgent, _Http]:
    """An agent; ``held``: the booking step has read 5 January back."""
    http, director = http or _Http(), _Director(verdicts or {}, delays)
    agent = PlaybookAgent(
        Playbook.from_yaml(yaml),
        talker_llm=_Talker("5 January, right?"),
        director_llm=director,
        http=http,
    )
    rt = director.runtime = agent.runtime
    await rt.start()
    if held:
        _write(rt, "name", "Asha")
        _write(rt, "date", "2027-01-05", "provisional")
        await rt.redirect("b.confirm", "skipped ahead")
        _speak(rt, "That's 5 January, right?")
    return agent, http


async def _cut(agent: PlaybookAgent, text: str, wait: float = 0.03) -> None:
    """A turn whose stream the host drops before any speech, without waiting."""
    agent._talker_timer._inner.delay = 5.0  # type: ignore[attr-defined]
    stream = agent.stream_turn(text)
    step = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(wait)
    step.cancel()
    agent._talker_timer._inner.delay = 0.0  # type: ignore[attr-defined]


async def _later(rt: PlaybookRuntime) -> None:
    """Let what is still in flight land."""
    while rt._in_flight or rt._judging:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)


# -- one answer in several turns ---------------------------------------------


@pytest.mark.parametrize(
    "first, then",
    [
        ("No, I am not interested.", "Okay, thank you."),
        ("No, wait.", "Okay."),
        ("no, the 6th", "right"),
        ("नहीं।", "ठीक है।"),
    ],
)
async def test_no_then_okay_is_not_a_yes(first: str, then: str) -> None:
    refuse = _said("b.collect")
    verdicts = {"No, I am not interested.": refuse, "नहीं।": refuse}
    verdicts["no, the 6th"] = _said(date="2027-01-06")
    agent, http = await _agent(_refusable(YAML), verdicts)
    await _cut(agent, first)
    await agent.turn(then)
    assert http.sent == [] and not agent.runtime.state.ended


async def test_no_then_okay_without_an_agent_is_not_a_yes() -> None:
    rt, http = _rt()
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", "provisional")
    await rt.redirect("b.confirm", "skipped ahead")
    _speak(rt, "That's 5 January, right?")
    await rt.on_user_text("No, wait.")
    await rt.on_user_text("Okay.")
    assert http.calls == []


async def test_no_then_okay_on_the_collecting_step_confirms_nothing() -> None:
    first = _said("b.confirm", name="Asher", date="2027-01-05")
    rt, http = _rt(YAML, [first, _said(), _said("b.confirm")])
    await rt.start()
    await rt.on_user_text("Asha, 5 January, book it")
    _speak(rt, "Asher, on 5 January?")
    await rt.on_user_text("No, wait.")
    await rt.on_user_text("Okay.")
    assert http.calls == [] and rt.state.slots["name"].status == "provisional"


async def test_refusal_in_the_whole_answer_stands() -> None:
    """The last piece alone is a yes, so the move it came with was dropped."""
    back = _said("b.collect", date="2027-01-06")
    rt, http = _rt(_refusable(YAML), [_said(), back])
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05", "provisional")
    await rt.redirect("b.confirm", "skipped ahead")
    _speak(rt, "That's 5 January, right?")
    await rt.on_user_text("No, wait.")
    await rt.on_user_text("Okay.")
    assert http.calls == [] and rt.state.checkpoint_id == "b.collect"


@pytest.mark.parametrize("first, then", [("Um.", "Yes."), ("Yes.", "Book it.")])
async def test_a_yes_in_two_turns_books_once(first: str, then: str) -> None:
    agent, http = await _agent()
    await _cut(agent, first)
    await agent.turn(then)
    assert http.sent == [("book", "2027-01-05")]
    assert agent.runtime.state.outcome == "booked"


async def test_correction_survives_the_next_fragment() -> None:
    agent, http = await _agent(verdicts={"no, the 6th": _said(date="2027-01-06")})
    await _cut(agent, "no, the 6th")
    await agent.turn("right")
    assert agent.runtime.state.slots["date"].value == "2027-01-06"
    _speak(agent.runtime, "6 January, right?")
    await agent.turn("yes")
    assert http.sent == [("book", "2027-01-06")]


@pytest.mark.parametrize("status", [500, 400])
@pytest.mark.parametrize("yaml", [ON_ENTER_YAML, YAML])
async def test_failed_booking_is_not_undone_by_the_next_fragment(
    yaml: str, status: int
) -> None:
    """Undone, the agent said "Booked", or sent the request again."""
    yaml = _swap(yaml, "gate: hard\n", "gate: hard\n        on_failure: b.sorry\n")
    yaml = _swap(
        yaml,
        "      - id: close\n",
        "      - {id: sorry, goal: 'Apologise'}  # unscripted: slow to speak\n"
        "      - id: close\n",
    )
    failed = '          - {when: "not results.booking.ok", judge: expr, to: b.sorry}\n'
    yaml = _swap(yaml, "      - {id: sorry", failed + "      - {id: sorry")
    agent, http = await _agent(yaml, http=_Http(status={"book": [status]}))
    await _cut(agent, "Yes.")
    done = await agent.turn("Book it.")
    assert "Booked" not in done.text and len(http.sent) == 1
    assert agent.runtime.state.checkpoint_id == "b.sorry"


async def _ready(delay: float = 0.1) -> tuple[PlaybookAgent, _Http]:
    """The collecting step with both details agreed; "yes" and "okay" move on."""
    go = _said("b.confirm")
    agent, http = await _agent(
        YAML,
        {"yes": go, "okay": go, "no, the 6th": _said(date="2027-01-06")},
        {"yes": delay, "no, the 6th": delay},
        held=False,
    )
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05")
    _speak(agent.runtime, "Asha, on 5 January. Shall I book it?")
    return agent, http


async def test_correction_while_the_yes_is_judged_stops_the_booking() -> None:
    agent, http = await _ready()
    await _cut(agent, "yes")
    await agent.turn("no, the 6th")
    await _later(agent.runtime)
    assert http.sent == []
    assert agent.runtime.state.slots["date"].value == "2027-01-06"


async def test_webhook_waits_for_a_line_from_the_moment_it_is_logged() -> None:
    """Its verdict has not even been asked for yet, only the line is there."""
    agent, _ = await _ready()
    rt = agent.runtime
    rt.log.append(UtteranceEvent(role="user", text="no, the 6th"))
    line = rt.hear()
    waiting = asyncio.ensure_future(rt._caller_heard(rt._pb.tool("create_booking")))
    await asyncio.sleep(0.01)
    assert not waiting.done()
    # A newer line in the log must not leave this one waiting for ever.
    rt.log.append(UtteranceEvent(role="user", text="okay"))
    await rt.on_user_text("no, the 6th", record=False, line=line)
    await asyncio.wait_for(waiting, 0.05)
    assert rt._judging == {}


@pytest.mark.parametrize("delay", [0.0, 0.1])  # its verdict landed, or is pending
async def test_correction_before_an_okay_is_not_lost(delay: float) -> None:
    agent, http = await _ready(delay)
    await _cut(agent, "no, the 6th")
    await agent.turn("okay")
    await _later(agent.runtime)
    assert http.sent == []
    assert agent.runtime.state.slots["date"].value == "2027-01-06"


async def test_late_verdict_does_not_undo_a_newer_correction() -> None:
    fixes = {"no, the 6th": _said(date="2027-01-06")}
    fixes["no, the 7th"] = _said(date="2027-01-07")
    agent, http = await _agent(YAML, fixes, {"no, the 6th": 0.15})
    await _cut(agent, "no, the 6th")
    await agent.turn("no, the 7th")
    await _later(agent.runtime)
    assert agent.runtime.state.slots["date"].value == "2027-01-07"
    assert http.sent == []


async def test_yes_taken_back_before_its_verdict_books_nothing() -> None:
    agent, http = await _agent(YAML, {}, {"yes": 0.1})
    await _cut(agent, "yes")
    await agent.turn("no, not yet")
    await _later(agent.runtime)
    assert http.sent == []


async def test_refusal_during_a_look_up_survives_a_further_line() -> None:
    stop = {"no, stop": _said("b.collect")}
    agent, http = await _agent(
        _refusable(_LOOK_FIRST), stop, {"no, stop": 0.1}, _Http(delay=0.2)
    )
    await _cut(agent, "yes")
    await _cut(agent, "no, stop")
    await agent.turn("please")
    await _later(agent.runtime)
    assert [name for name, _ in http.sent] == ["look"]


async def test_two_lines_at_once_leave_nothing_waiting() -> None:
    agent, http = await _ready(0.0)
    await asyncio.gather(agent.turn("no, the 6th"), agent.turn("okay"))
    assert agent.runtime._judging == {}
    assert http.sent == []


async def _spoken(agent: PlaybookAgent, text: str, wait: float = 0.05) -> None:
    """A turn the caller talks over once its short reply is out."""
    turn = asyncio.ensure_future(_drain(agent, text))
    await asyncio.sleep(wait)
    turn.cancel()


async def _drain(agent: PlaybookAgent, text: str) -> str:
    return "".join([c.text or "" async for c in agent.stream_turn(text)])


def _soft(yaml: str) -> str:
    """The agent answers before the verdict is in, and reads nothing back."""
    goal = '        goal: "Get name and date"\n'
    yaml = _swap(yaml, goal, goal + "        gate: soft\n")
    yaml = yaml.replace("required: true}", "required: true, gate: soft}")
    return yaml.replace("gate: hard", "gate: soft")


@pytest.mark.parametrize("spoken", [True, False])
async def test_slow_older_correction_does_not_win_over_the_newer_one(
    spoken: bool,
) -> None:
    said = {
        "no, the 7th": _said(date="2027-01-07"),
        "sorry, the 5th, book it": _said("b.confirm", date="2027-01-05"),
    }
    agent, http = await _agent(_soft(YAML), said, {"no, the 7th": 0.3}, held=False)
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05")
    first = _spoken if spoken else _cut
    await first(agent, "no, the 7th")
    await agent.turn("sorry, the 5th, book it")
    await _later(agent.runtime)
    assert agent.runtime.state.slots["date"].value == "2027-01-05"
    assert ("book", "2027-01-07") not in http.sent


async def test_slow_yes_does_not_book_after_a_newer_refusal() -> None:
    said = {"yes": _said("b.confirm")}
    agent, http = await _agent(_soft(YAML), said, {"yes": 0.3}, held=False)
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05")
    await _spoken(agent, "yes")
    await agent.turn("no wait, stop")
    await _later(agent.runtime)
    assert http.sent == []


async def test_a_yes_and_a_slow_yes_please_book_once() -> None:
    go = _said("b.confirm")
    agent, http = await _agent(
        _soft(YAML), {"yes": go, "yes please": go}, {"yes please": 0.3}, held=False
    )
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05")
    await _spoken(agent, "yes", 0.01)
    await agent.turn("yes please")
    await _later(agent.runtime)
    assert [name for name, _ in http.sent] == ["book"]


@pytest.mark.parametrize("yaml", [_LOOK_FIRST, _LOOK_ON_ENTER])
async def test_refusal_that_took_effect_is_not_rewound(yaml: str) -> None:
    stop = {"no, stop": _said("b.collect")}
    agent, http = await _agent(_refusable(yaml), stop, {}, _Http(delay=0.08))
    await _cut(agent, "yes")
    await _cut(agent, "no, stop", 0.1)  # the look-up is over by now
    await agent.turn("okay")
    await _later(agent.runtime)
    assert [name for name, _ in http.sent] == ["look"]


async def test_step_entered_again_during_its_look_up_books_once() -> None:
    yaml = _swap(_LOOK_ON_ENTER, "    tier: irreversible\n", _ONCE)
    go = _said("b.confirm")
    said = {"no, stop": _said("b.collect"), "book it then": go}
    said[("b.collect", "yes")] = go
    agent, http = await _agent(_refusable(yaml), said, {}, _Http(delay=0.2))
    await _cut(agent, "yes")
    await _cut(agent, "no, stop")
    with anyio.fail_after(2):  # the two entries used to wait for each other
        await agent.turn("book it then")
        await _later(agent.runtime)
        assert [name for name, _ in http.sent] == ["look"]  # "stop" still counts
        await agent.turn("yes")
        await _later(agent.runtime)
    assert [name for name, _ in http.sent].count("book") == 1
    assert agent.runtime._in_flight == []


_NOTE = "url: 'https://api.test/look'"


@pytest.mark.parametrize(
    "tool, judging, sending, status, step, sent",
    [
        ("", 0.0, 0.2, 200, "objection", 2),  # looking up when it goes on
        ("", 0.2, 0.0, 200, "objection", 1),  # not judged yet
        (", method: POST", 0.0, 0.2, 200, "bye", 1),  # may be on its way
        (", method: POST", 0.0, 0.0, 500, "objection", 2),  # as without `requires`
        (", method: POST, tier: compensable", 0.0, 0.0, 500, "bye", 1),
    ],
)
async def test_a_split_answer_is_routed_once_unless_it_sent_something(
    tool: str, judging: float, sending: float, status: int, step: str, sent: int
) -> None:
    routes = {
        "no": _said("b.objection"),
        "not now": _said("b.objection"),
        ("b.objection", "not now"): _said("b.bye"),
    }
    http = _Http(delay=sending, status={"look": [status]})
    yaml = _swap(_ROUTED, _NOTE, _NOTE + tool)
    agent, _ = await _agent(yaml, routes, {"no": judging}, http, held=False)
    await _cut(agent, "no", 0.05)
    await agent.turn("not now")
    await _later(agent.runtime)
    assert agent.runtime.state.checkpoint_id == f"b.{step}"
    assert len(http.sent) == sent


async def test_yes_does_not_return_a_call_a_webhook_moved() -> None:
    agent, http = await _ready()
    await _cut(agent, "yes")
    await agent.runtime.redirect("b.collect", "started over")
    await _later(agent.runtime)
    assert http.sent == []
    assert agent.runtime.state.checkpoint_id == "b.collect"


async def test_on_enter_booking_waits_for_a_line_said_during_its_check() -> None:
    said = {"no, the 6th": _said(date="2027-01-06")}
    agent, http = await _agent(ON_ENTER_YAML, said, {"no, the 6th": 0.1}, held=False)
    rt = agent.runtime

    async def correct() -> None:
        await _cut(agent, "no, the 6th")

    rt._intercept_llm = _Classifier(True, correct)
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    await _later(rt)
    assert http.sent == []


@pytest.mark.parametrize("requires", [True, False])
async def test_run_once_tool_is_sent_once_when_left_twice(requires: bool) -> None:
    yaml = _swap(_LOOK_ON_ENTER, "    tier: irreversible\n", _ONCE)
    if not requires:
        yaml = _bare(yaml)
    agent, http = await _agent(yaml, http=_Http(delay=0.1), held=False)
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        for step in ("confirm", "collect", "confirm", "collect"):
            tg.start_soon(agent.runtime.redirect, f"b.{step}", "go")
            await anyio.sleep(0.04)
        if requires:  # the entries used to wait for each other
            tg.start_soon(agent.runtime.redirect, "b.confirm", "go")
            tg.cancel_scope.deadline = anyio.current_time() + 2
    assert not tg.cancel_scope.cancelled_caught
    assert [name for name, _ in http.sent].count("book") == 1


async def test_cancelled_turn_drops_its_verdict_without_requires() -> None:
    """As before this feature: the caller's next line is judged alone."""
    said = {"yes": _said("b.confirm")}
    agent, http = await _agent(_plain(_soft(YAML)), said, {"yes": 0.1}, held=False)
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05")
    await _spoken(agent, "yes")
    await agent.turn("no, stop")
    await _later(agent.runtime)
    assert http.sent == []


async def test_call_that_ends_after_its_turn_was_cancelled_is_saved(
    tmp_path: Path,
) -> None:
    rule = "judge: llm, to: b.confirm, requires: [name, date]}\n"
    bye = '          - {when: "says bye", judge: llm, to: b.close}\n'
    yaml = _swap(_soft(YAML), rule, rule + bye)
    agent, _ = await _agent(yaml, {"bye": _said("b.close")}, {"bye": 0.1}, held=False)
    agent._traversal_dir = tmp_path
    await _spoken(agent, "bye")
    await _later(agent.runtime)
    assert agent.runtime.state.ended
    await asyncio.sleep(0.05)
    assert len(list(tmp_path.iterdir())) == 1


async def test_filler_that_was_streamed_is_not_the_read_back() -> None:
    agent, http = await _agent(YAML, {}, {"hm": 0.2})
    agent._talker._barrier_timeout = 0.02
    spoken = await _drain(agent, "hm")
    filler = spoken.partition("5 January")[0]
    assert filler
    agent.mark_interrupted(filler)
    await agent.turn("yes")
    assert http.sent == []


@pytest.mark.parametrize("cut", ["One moment", None])
async def test_filler_does_not_count_as_the_read_back(cut: str | None) -> None:
    agent, _ = await _agent()
    rt = agent.runtime
    rt.log.append(UtteranceEvent(role="user", text="the 5th"))
    filler = "One moment, let me check. "
    agent._last_turn = _TurnMark(
        user_version=rt.log.version, started=0.0, filler=filler
    )
    _speak(rt, "That's 5 January, right?")
    agent.mark_interrupted(cut or filler)
    assert rt.state.transcript[-1].text.strip() == "[interrupted by caller]"
    agent.mark_interrupted(filler + "That's 5")
    assert rt.state.transcript[-1].text == "That's 5 [interrupted by caller]"


@pytest.mark.parametrize("requires", [True, False])
async def test_a_line_cut_off_by_the_next_one_is_kept(requires: bool) -> None:
    agent, http = await _ready()
    if not requires:
        plain = _bare(YAML)
        agent, http = await _agent(plain, {}, {"yes": 0.1}, held=False)
    for line in ("yes", "no, not yet"):
        await _cut(agent, line)
    await agent.turn("hmm")
    await _later(agent.runtime)
    said = [m.text for m in agent.runtime.state.transcript if m.role == "user"]
    lines = ["yes", "no, not yet", "hmm"]
    assert said == lines if requires else sorted(said) == sorted(lines)
    assert http.sent == []


async def test_line_is_judged_though_the_host_cancels_its_turn() -> None:
    """The reply was out before the verdict; the host then cancelled the turn."""
    yaml = _swap(_LOOK_FIRST, "gate: hard\n", "gate: soft\n")
    fix = {"no, the 6th": _said(date="2027-01-06")}
    agent, http = await _agent(yaml, fix, {"no, the 6th": 0.1}, _Http(delay=0.2))
    await _cut(agent, "yes")

    async def talk() -> None:
        await agent.turn("no, the 6th")

    turn = asyncio.ensure_future(talk())
    await asyncio.sleep(0.05)
    turn.cancel()
    await _later(agent.runtime)
    assert [name for name, _ in http.sent] == ["look"]
    assert agent.runtime.state.slots["date"].value == "2027-01-06"


# -- the line spoken after an advance ----------------------------------------

_SOFT = _swap(YAML, '        goal: "Get name and date"\n', "        gate: soft\n")
_SOFT = _swap(_SOFT, "date: {type: date, required: true}", "date: {type: str}")


class _TwoLines:
    """A stale reply the advance cuts, then the read-back of the new step."""

    def __init__(self, *readback) -> None:
        self.readback, self.calls = readback, 0

    async def stream(self, messages, **kwargs):
        self.calls += 1
        if self.calls == 1:
            yield "Sure, "
            await anyio.sleep(0.05)
            yield "let me see."
            yield " And then?"
            return
        for token in self.readback:
            if isinstance(token, Exception):
                raise token
            yield token


async def _advanced(*readback) -> tuple[PlaybookAgent, _Http]:
    book = _said("b.confirm", name="Asher", date="5 January")
    agent, http = await _agent(_SOFT, {"Asha, book it": book}, held=False)
    agent._talker_timer._inner = _TwoLines(*readback)  # type: ignore[attr-defined]
    return agent, http


@pytest.mark.parametrize("corrected", [False, True])
async def test_yes_to_a_cut_off_second_line_books_nothing(corrected: bool) -> None:
    agent, http = await _advanced("Okay?", " So Asher, 5 January, right?")
    stream = agent.stream_turn("Asha, book it")
    async for chunk in stream:
        if "Okay?" in chunk.text:
            break
    await stream.aclose()
    if corrected:
        agent.mark_interrupted("Okay?")
    last = agent.runtime.state.transcript[-1]
    assert last.role == "assistant" and last.text.startswith("Okay?")
    await agent.turn("yes")
    assert http.sent == []


async def test_yes_to_a_recovery_second_line_books_nothing() -> None:
    agent, http = await _advanced(RuntimeError("down"))
    heard = await agent.turn("Asha, book it")
    assert RECOVERY_LINE in heard.text
    await agent.turn("yes")
    assert http.sent == []


@pytest.mark.parametrize(
    "heard, sent",
    [
        ("Sure, let me see. So Ash", 0),
        ("Sure, let", 0),
        ("Sure, let me see. So Asher, 5 January, right?", 1),
    ],
)
async def test_heard_text_covers_both_lines_of_the_turn(heard: str, sent: int) -> None:
    agent, http = await _advanced("So Asher, 5 January, right?")
    await agent.turn("Asha, book it")
    agent.mark_interrupted(heard)
    await agent.turn("yes")
    assert len(http.sent) == sent


# -- the caller speaks while a request is on its way -------------------------


@pytest.mark.parametrize("yaml", [_LOOK_FIRST, _LOOK_ON_ENTER])
@pytest.mark.parametrize("yes_delay", [0.0, 0.1])
async def test_refusal_during_the_look_up_stops_the_booking(
    yes_delay: float, yaml: str
) -> None:
    agent, http = await _agent(
        _refusable(yaml),
        {"no wait, stop": _said("b.collect")},
        {"yes": yes_delay, "no wait, stop": 0.02},
        _Http(delay=0.2),
    )
    await _cut(agent, "yes", wait=0.05)
    await agent.turn("no wait, stop")
    await _later(agent.runtime)
    assert "book" not in [name for name, _ in http.sent]
    assert agent.runtime.state.checkpoint_id == "b.collect"


@pytest.mark.parametrize("line", ["wait, the 6th", "hello?", "yes please"])
@pytest.mark.parametrize("how", ["pipeline", "on_enter", "webhook"])
async def test_only_a_yes_during_the_look_up_lets_the_booking_go(
    how: str, line: str
) -> None:
    """A webhook has nobody to ask again: it goes by the verdict."""
    booked = line == "yes please" or (how == "webhook" and line == "hello?")
    yaml = _LOOK_ON_ENTER if how == "on_enter" else _LOOK_FIRST
    fix = {"wait, the 6th": _said(date="2027-01-06")}
    agent, http = await _agent(yaml, fix, {line: 0.15}, _Http(delay=0.05), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    paid = ExternalEvent(kind="webhook", name="paid", payload={})
    async with anyio.create_task_group() as tg:
        if how == "webhook":
            tg.start_soon(rt.on_external, paid)
        else:
            tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.02)
        tg.start_soon(rt.on_user_text, line)
    assert [name for name, _ in http.sent] == ["look"] + ["book"] * booked


@pytest.mark.parametrize("yaml", [_LOOK_FIRST, _LOOK_ON_ENTER])
@pytest.mark.parametrize("webhook", [True, False])
async def test_nothing_waits_for_a_verdict_for_ever(
    monkeypatch, webhook: bool, yaml: str
) -> None:
    monkeypatch.setattr(runtime_mod, "_JUDGE_WAIT_S", 0.05)
    agent, http = await _agent(yaml, {}, {"hello?": 0.5}, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "hello?")
        await anyio.sleep(0.01)
        with anyio.fail_after(0.3):
            if webhook:
                await rt.on_external(ExternalEvent(kind="webhook", name="paid"))
            else:
                await rt.redirect("b.confirm", "go")
        assert (("book", "2027-01-05") in http.sent) is webhook


_CALL_BACK = _swap(
    _refusable(_LOOK_FIRST),
    "      - id: close\n",
    "      - {id: callback, on_failure: b.unbooked, goal: 'Call back', on_enter: [call_back]}\n"
    "      - id: close\n",
)
_CALL_BACK = _swap(
    _swap(
        _CALL_BACK,
        _REFUSE,
        _REFUSE + '          - {when: "wants a call", judge: llm, to: b.callback}\n',
    ),
    "tools:\n",
    "tools:\n  - {id: call_back, method: POST, url: 'https://api.test/call_back',"
    " tier: compensable, requires: [name]}\n",
)


@pytest.mark.parametrize("gap", [0.02, 0.15, 0.25])
@pytest.mark.parametrize("then", ["Thank you", "okay", "hello?"])
async def test_refusal_towards_another_guarded_step_is_not_lost(
    gap: float, then: str
) -> None:
    """The verdict on the first line came after the second one was said."""
    said = {"no, call me instead": _said("b.callback")}
    slow = {"no, call me instead": 0.1}
    agent, http = await _agent(_CALL_BACK, said, slow, _Http(delay=0.3))
    await _cut(agent, "yes")
    await _cut(agent, "no, call me instead", gap)
    await agent.turn(then)
    await _later(agent.runtime)
    assert "book" not in [name for name, _ in http.sent]


async def test_quick_stop_is_not_held_up_by_a_stalled_line() -> None:
    stop = {"no, stop": _said("b.collect")}
    agent, http = await _agent(
        _refusable(_LOOK_FIRST), stop, {"um, so": 5.0}, _Http(delay=0.1)
    )
    await _cut(agent, "yes")
    await _cut(agent, "um, so", 0.01)
    with anyio.fail_after(1):
        await agent.turn("no, stop")
    assert [name for name, _ in http.sent] == ["look"]
    assert agent.runtime.state.checkpoint_id == "b.collect"


async def test_yes_to_the_new_read_back_books_despite_a_stalled_line() -> None:
    """The stalled line takes the first yes back, not every later one."""
    agent, http = await _agent(_LOOK_FIRST, {}, {"um, so": 5.0}, _Http(delay=0.1))
    await _cut(agent, "yes")
    await _cut(agent, "um, so", 0.01)
    await asyncio.sleep(0.15)
    assert [name for name, _ in http.sent] == ["look"]
    _speak(agent.runtime, "5 January, right?")
    with anyio.fail_after(1):
        await agent.turn("yes")
    assert [name for name, _ in http.sent] == ["look", "look", "book"]


async def test_agent_may_ask_again_for_what_was_taken_back() -> None:
    """A note told it not to: it had the detail when the caller said "yes"."""
    stop = {"no, stop": _said("b.collect")}
    agent, _ = await _agent(_refusable(_LOOK_FIRST), stop, http=_Http(delay=0.1))
    await _cut(agent, "yes")
    await _cut(agent, "no, stop")
    await _later(agent.runtime)
    await agent.runtime.check_repairs()
    assert agent.runtime.state.checkpoint_id == "b.collect"
    assert "instead of re-asking" not in (agent.runtime.state.steering_note or "")


@pytest.mark.parametrize("tier", ["irreversible", "compensable"])
async def test_soft_detail_that_was_taken_back_needs_a_yes(tier: str) -> None:
    """Hearing it is enough for ``gate: soft``, but the model repeats what it
    already knows with every verdict."""
    known = _said(name="Asha", date="2027-01-05")
    yaml = _swap(_soft(_LOOK_FIRST), "tier: irreversible", f"tier: {tier}")
    agent, http = await _agent(
        yaml, {"hello?": known, "hm": known}, {}, _Http(delay=0.1), held=False
    )
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    first = asyncio.ensure_future(rt.redirect("b.confirm", "go"))
    await asyncio.sleep(0.03)
    await agent.turn("hello?")
    await first
    await agent.turn("hm")
    assert [name for name, _ in http.sent] == ["look"]
    _speak(rt, "5 January, right?")
    await agent.turn("yes")
    assert [name for name, _ in http.sent] == ["look", "look", "book"]


@pytest.mark.parametrize("how", ["on_enter", "pipeline"])
async def test_a_step_on_the_way_to_the_booking_counts_as_running(how: str) -> None:
    run = "on_enter: [look]" if how == "on_enter" else "pipeline: check"
    step = f"      - {{id: check, goal: 'Check', {run}, advance_when: ["
    step += "{when: 'slots.name', judge: expr, to: b.confirm}]}\n"
    yaml = _swap(YAML, "      - id: close\n", step + "      - id: close\n")
    yaml = _swap(yaml, "tools:\n", _LOOK_TOOL)
    yaml = _swap(
        yaml, "pipelines:\n", "pipelines:\n  - {id: check, steps: [{tool: look}]}\n"
    )
    agent, http = await _agent(yaml, http=_Http(delay=0.1), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.check", "go")
        await anyio.sleep(0.03)
        tg.start_soon(rt.on_user_text, "no, wait")  # judged long before the end
    assert [name for name, _ in http.sent] == ["look"]
    assert rt.state.checkpoint_id == "b.confirm"


_FIND = (
    "tools:\n  - {id: find, url: 'https://api.test/find', slot_updates: {ref: id}}\n"
)


def _by_look_up(yaml: str) -> str:
    """The booking also needs a ``ref`` that only a tool writes."""
    yaml = _swap(yaml, "requires: [name, date]\npipe", "requires: [ref]\npipe")
    return _swap(yaml, "tools:\n", _FIND)


_FIND_ON_ENTER = _by_look_up(
    _swap(ON_ENTER_YAML, "[create_booking]\n", "[find, create_booking]\n")
)
_FIND_FIRST = _swap(
    _by_look_up(_LOOK_FIRST.replace(_LOOK_TOOL, "tools:\n")).replace("look", "find"),
    "date: {type: date, required: true}\n",
    "date: {type: date, required: true}\n          ref: {type: str}\n",
)


@pytest.mark.parametrize("yaml", [_FIND_ON_ENTER, _FIND_FIRST])
@pytest.mark.parametrize("line", ["no, stop", "hello?"])
async def test_what_a_look_up_writes_after_a_stop_is_not_agreed(
    yaml: str, line: str
) -> None:
    """The stop is judged long after the look-up is back."""
    http = _Http(delay=0.1)
    agent, _ = await _agent(yaml, {}, {line: 0.5}, http, held=False)
    rt = agent.runtime
    if yaml is _FIND_FIRST:  # an earlier step looked it up; this one refreshes it
        _write(rt, "ref", "x")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.03)
        tg.start_soon(rt.on_user_text, line)
    assert "book" not in [name for name, _ in http.sent]
    await agent.turn("hm")  # the agent asks: nobody can give the ref, but agree
    await agent.turn("yes")
    assert [name for name, _ in http.sent].count("book") == 1


async def test_stop_holds_until_the_next_yes_wherever_the_call_goes() -> None:
    agent, http = await _agent(_FIND_ON_ENTER, http=_Http(delay=0.1), held=False)
    rt = agent.runtime
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.03)
        tg.start_soon(rt.on_user_text, "no, stop")
    assert [name for name, _ in http.sent] == ["find"]
    await rt.redirect("b.collect", "refused")
    await rt.redirect("b.confirm", "asked for it after all")
    assert [name for name, _ in http.sent] == ["find"]
    _speak(rt, "Shall I still book it?")
    await agent.turn("yes")
    assert [name for name, _ in http.sent] == ["find", "find", "book"]


@pytest.mark.parametrize("tier", ["irreversible", "compensable"])
@pytest.mark.parametrize("line", ["no, stop", "yes"])
async def test_repeating_a_known_detail_is_no_yes(line: str, tier: str) -> None:
    """Models return what they already know along with any line."""
    slots = "slots: {date: {type: date, gate: soft}}"
    step = f"      - {{id: check, goal: 'Check', on_enter: [look], {slots}, "
    step += "advance_when: [{when: 'results.look.ok', judge: expr, to: b.confirm}]}\n"
    yaml = _swap(_soft(YAML), "      - id: close\n", step + "      - id: close\n")
    yaml = _swap(yaml, "tools:\n", _LOOK_TOOL[:-2] + ", store_response_as: look}\n")
    yaml = _swap(yaml, "tier: irreversible", f"tier: {tier}")
    known = _said(name="Asha", date="2027-01-05")
    said = {"no, stop": known, "yes": known}
    agent, http = await _agent(yaml, said, {}, _Http(delay=0.1), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.check", "go")
        await anyio.sleep(0.03)
        tg.start_soon(rt.on_user_text, line)
    assert ("book" in dict(http.sent)) is (line == "yes")
    if line != "yes":
        _speak(rt, "Asha, 5 January, right?")
        await agent.turn("yes")
        assert [name for name, _ in http.sent] == ["look", "book"]


@pytest.mark.parametrize("judged", [0.01, 0.5])
async def test_stop_on_the_way_counts_for_the_look_up_of_the_next_step(
    judged: float,
) -> None:
    step = "      - {id: check, goal: 'Check', on_enter: [look], advance_when: ["
    step += "{when: 'results.look.ok', judge: expr, to: b.confirm}]}\n"
    yaml = _swap(_FIND_ON_ENTER, "      - id: close\n", step + "      - id: close\n")
    yaml = _swap(yaml, "tools:\n", _LOOK_TOOL[:-2] + ", store_response_as: look}\n")
    agent, http = await _agent(yaml, {}, {"no, stop": judged}, _Http(0.1), held=False)
    agent.runtime.log.append(UtteranceEvent(role="user", text="book it"))
    _write(agent.runtime, "name", "Asha")
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent.runtime.redirect, "b.check", "go")
        await anyio.sleep(0.03)
        tg.start_soon(agent.runtime.on_user_text, "no, stop")
    assert [name for name, _ in http.sent] == ["look"]


@pytest.mark.parametrize("how", ["interrupt:goodbye", "policy:silence"])
async def test_refusal_on_a_step_that_cannot_ask_stops_its_tool(how: str) -> None:
    yaml = _swap(
        _LOOK_ON_ENTER,
        "      - id: close\n",
        "      - {id: bye, on_failure: b.unbooked, on_enter: [look, create_booking], terminal: true}\n"
        "      - id: close\n",
    )
    yaml += "interrupts: [{id: goodbye, when: 'says goodbye', to: b.bye}]\n"
    agent, http = await _agent(yaml, http=_Http(delay=0.1), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt._advance, "b.bye", how, [])
        await anyio.sleep(0.03)
        tg.start_soon(rt.on_user_text, "no, don't")
    assert [name for name, _ in http.sent] == ["look"]


async def test_webhook_that_writes_the_detail_again_gives_no_agreement() -> None:
    held = "  - {id: held, url: 'https://api.test/held', slot_updates: {ref: id}}\n"
    yaml = _swap(_FIND_ON_ENTER, "tools:\n", "tools:\n" + held)
    yaml = _swap(
        yaml, "pipelines:\n", "pipelines:\n  - {id: w, steps: [{tool: held}]}\n"
    )
    yaml = _swap(
        yaml, "handlers:\n", "handlers:\n  - {id: w, on: webhook.held, pipeline: w}\n"
    )
    agent, http = await _agent(yaml, http=_Http(delay=0.05), held=False)
    rt = agent.runtime
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.02)
        tg.start_soon(rt.on_user_text, "no, stop")
    await rt.on_external(ExternalEvent(kind="webhook", name="held"))
    assert [name for name, _ in http.sent] == ["find", "held"]
    await agent.turn("hm")
    await agent.turn("yes")
    assert [name for name, _ in http.sent] == ["find", "held", "book"]


@pytest.mark.parametrize("tier", ["irreversible", "compensable"])
@pytest.mark.parametrize("day", ["2027-01-05", "2027-01-06"])
async def test_naming_a_value_after_a_stop_is_no_yes(day: str, tier: str) -> None:
    ask = "wait, what does that day cost?"
    yaml = _swap(_LOOK_FIRST, "tier: irreversible", f"tier: {tier}")
    said = {ask: _said(date=day)}
    agent, http = await _agent(yaml, said, {}, _Http(delay=0.1), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.03)
        tg.start_soon(rt.on_user_text, "no, stop")
    await agent.turn(ask)
    assert [name for name, _ in http.sent] == ["look"]
    now = rt.state.slots["date"].value  # what the agent asks about
    await agent.turn("yes")
    assert http.sent[1:] == [("look", None), ("book", now)]


async def test_repeating_the_detail_does_not_hold_the_turn_budget_back() -> None:
    goal = '        goal: "Book it"\n'
    budget = "        turn_budget: 2\n        on_failure: b.collect\n"
    yaml = _swap(_LOOK_FIRST, "        on_failure: b.unbooked\n", "")
    yaml = _swap(yaml, goal, goal + budget)
    said = {"yes, for the 5th": _said(date="2027-01-05")}
    agent, http = await _agent(yaml, said, {}, _Http(delay=0.1), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.03)
        tg.start_soon(rt.on_user_text, "hello?")
    for _ in range(4):
        await agent.turn("yes, for the 5th")
    assert rt.state.checkpoint_id == "b.collect"


async def test_answers_the_step_itself_asks_for_take_nothing_back() -> None:
    goal = '        goal: "Book it"\n'
    slots = "        slots: {phone: {type: str, required: true}, "
    slots += "town: {type: str, required: true}}\n"
    said = {"98100": _said(phone="98100"), "Pune": _said(town="Pune")}
    agent, http = await _agent(_swap(YAML, goal, goal + slots), said, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    await agent.turn("okay")
    await agent.turn("98100")
    assert http.sent == [] and not rt.state.taken_back
    await agent.turn("Pune")
    assert not rt.state.taken_back


async def test_webhook_result_survives_a_split_answer() -> None:
    yaml = _swap(
        YAML,
        "      - id: close\n",
        "      - {id: vip, goal: 'VIP'}\n      - id: close\n",
    )
    yaml = _swap(yaml, "tools:\n", _LOOK_TOOL)
    route = "  - {id: w, steps: [{tool: look, on: {ok: b.vip}}]}\n"
    yaml = _swap(yaml, "pipelines:\n", "pipelines:\n" + route)
    yaml = _swap(
        yaml, "handlers:\n", "handlers:\n  - {id: w, on: webhook.w, pipeline: w}\n"
    )
    agent, _ = await _agent(yaml, {}, {"hmm let me see": 0.2}, held=False)
    await _cut(agent, "hmm let me see", 0.01)
    await agent.runtime.on_external(ExternalEvent(kind="webhook", name="w"))
    assert agent.runtime.state.checkpoint_id == "b.vip"
    await agent.turn("okay so")
    assert agent.runtime.state.checkpoint_id == "b.vip"


@pytest.mark.parametrize("slow_first", [True, False])
async def test_first_value_from_an_older_line_is_not_agreed_after_a_stop(
    slow_first: bool,
) -> None:
    delays = {"the 5th": 0.2 if slow_first else 0.05, "no, stop": 0.1}
    said = {"the 5th": _said(date="2027-01-05")}
    yaml = _swap(_soft(YAML), "requires: [name, date]\npipe", "requires: [date]\npipe")
    agent, http = await _agent(yaml, said, delays, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    await rt.redirect("b.confirm", "skipped ahead")
    await _cut(agent, "the 5th", 0.01)
    await agent.turn("no, stop")
    await _later(rt)
    await agent.turn("hm")
    assert rt.state.slots["date"].value == "2027-01-05" and http.sent == []


async def test_older_value_followed_by_a_yes_is_read_back_once() -> None:
    said = {"the 5th": _said(date="2027-01-05")}
    agent, http = await _agent(_soft(YAML), said, {"the 5th": 0.1}, held=False)
    _write(agent.runtime, "name", "Asha")
    await agent.runtime.redirect("b.confirm", "skipped ahead")
    await _cut(agent, "the 5th", 0.01)
    await agent.turn("please")
    await _later(agent.runtime)
    assert http.sent == []
    await agent.turn("hm")
    await agent.turn("yes")
    assert http.sent == [("book", "2027-01-05")]


@pytest.mark.parametrize("requires", [True, False])
async def test_supervisor_does_not_book_past_a_later_refusal(requires: bool) -> None:
    yaml = _soft(YAML if requires else _plain(YAML))
    agent, http = await _agent(yaml, held=False)

    class _Late:
        fired = False

        async def review(self, runtime) -> SupervisorDecision | None:
            if self.fired:
                return None
            self.fired = True
            await anyio.sleep(0.1)
            return SupervisorDecision(action="redirect", to_checkpoint="b.confirm")

        async def apply(self, runtime, decision) -> list[str]:
            return await runtime.redirect(decision.to_checkpoint, "stuck")

    agent._supervisor = _Late()  # type: ignore[assignment]
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent.turn, "hmm")
        await anyio.sleep(0.03)
        await agent.turn("no, don't book it")
    assert bool(http.sent) is not requires  # without it nothing has changed


@pytest.mark.parametrize("line", [None, "hello?"])
async def test_strict_step_asks_again_for_what_was_taken_back(line) -> None:
    strict = "        gate: hard\n        strict: true\n        pipeline: book\n"
    yaml = _swap(_LOOK_FIRST, "        gate: hard\n        pipeline: book\n", strict)
    # A strict step cannot ask for a go-ahead, so it may not send an irreversible tool.
    yaml = yaml.replace("tier: irreversible", "tier: compensable")
    agent, http = await _agent(yaml, http=_Http(delay=0.1), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.03)
        if line:
            reply = await agent.turn(line)
            assert reply.text == "5 January, right?"
    if line:
        await agent.turn("yes")
    assert [name for name, _ in http.sent].count("book") == 1


_DECLARED = "            slots: {date: {type: date}}\n"


async def test_reply_closed_during_the_look_up_gets_no_repair_note() -> None:
    """It said "you already have the date", which then refused the booking."""
    goal = '        goal: "Book it"\n'
    yaml = _swap(_LOOK_ON_ENTER, goal, goal + _DECLARED[4:])
    agent, http = await _agent(yaml, http=_Http(delay=0.1))
    await _cut(agent, "yes")
    await _later(agent.runtime)
    assert [name for name, _ in http.sent] == ["look", "book"]
    notes = [e.text for e in agent.runtime.log.events if e.type == "steering_note"]
    assert not any("already have" in note for note in notes)


async def test_repair_note_comes_once_the_slow_verdict_is_in() -> None:
    said = {"the 5th": _said(date="2027-01-05")}
    agent, _ = await _agent(_soft(YAML), said, {"the 5th": 0.1}, held=False)
    _speak(agent.runtime, "And the date?")
    await _cut(agent, "the 5th", 0.01)
    assert not agent.runtime.state.steering_note
    await _later(agent.runtime)
    assert "You already have date" in (agent.runtime.state.steering_note or "")


async def test_stop_after_the_tool_was_refused_is_not_a_go_ahead() -> None:
    agent, http = await _agent()
    rt = agent.runtime
    _write(rt, "date", "2027-01-05")
    rt.log.append(SteeringNoteEvent(text="The price is 50", kind="repair"))
    await agent.turn("okay then")
    assert http.sent == []  # refused: the agent has to correct itself first
    await agent.turn("no, stop")
    await agent.turn("hm")
    assert http.sent == []


async def test_webhook_does_not_ask_again() -> None:
    said = {"the 5th": _said(date="2027-01-05")}
    agent, http = await _agent(_LOOK_FIRST, said, {}, _Http(delay=0.1), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.03)
        await rt.on_user_text("hello?")
    assert [name for name, _ in http.sent] == ["look"]
    await agent.turn("the 5th")  # repeated: still agreed to, still to be asked
    assert rt.state.taken_back
    await rt.on_external(ExternalEvent(kind="webhook", name="paid"))
    # The step goes on, and gets the webhook's booking instead of its own.
    assert [name for name, _ in http.sent] == ["look", "look", "book", "look"]
    assert rt.state.outcome == "booked"


async def test_lead_is_saved_on_a_goodbye_after_a_look_up_was_talked_over() -> None:
    yaml = _swap(_LOOK_ON_ENTER, "[look, create_booking]\n", "[look]\n")
    yaml = _swap(
        yaml,
        "      - id: close\n",
        "      - id: bye\n        on_failure: b.unbooked\n        on_enter: "
        "[create_booking]\n        terminal: true\n      - id: close\n",
    )
    yaml += "interrupts: [{id: goodbye, when: 'says goodbye', to: b.bye}]\n"
    bye = {"bye": {**_said(), "interrupt": "goodbye"}}
    agent, http = await _agent(yaml, bye, {}, _Http(delay=0.1), held=False)
    rt = agent.runtime
    rt._director._classify_goodbye = _yes  # type: ignore[method-assign]
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.03)
        await agent.turn("bye")
    assert [name for name, _ in http.sent] == ["look", "book"] and rt.state.ended


async def _yes(*_args, **_kwargs) -> bool:
    return True


@pytest.mark.parametrize("newer", ["and the 5th", "no, 98200"])
async def test_detail_no_tool_requires_is_kept_from_an_older_line(newer: str) -> None:
    date = "date: {type: date, required: true, gate: soft}\n"
    phone = "          phone: {type: str}\n"
    yaml = _swap(_soft(YAML), date, date + phone)
    said = {"Asha, 98100": _said(name="Asha", phone="98100")}
    said["no, 98200"] = _said(phone="98200")
    agent, _ = await _agent(yaml, said, {"Asha, 98100": 0.1}, held=False)
    await _cut(agent, "Asha, 98100", 0.01)
    await agent.turn(newer)
    await _later(agent.runtime)
    phone_slot = agent.runtime.state.slots["phone"]
    assert phone_slot.value == ("98200" if "98200" in newer else "98100")


async def test_what_a_rule_not_taken_would_set_does_not_count() -> None:
    rule = "requires: [name, date]}\n"
    yaml = _swap(YAML, rule, "requires: [name, date], set: {agreed: true}}\n")
    go = {"yes, go": _said("b.confirm")}
    agent, http = await _agent(yaml, go, {"yes, go": 0.1}, held=False)
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05")
    await _cut(agent, "yes, go", 0.01)
    await agent.turn("no, wait")
    await _later(agent.runtime)
    assert "agreed" not in agent.runtime.state.slots and http.sent == []


async def test_line_during_the_request_itself_does_not_hold_the_step() -> None:
    rule = '{when: "pipeline.ok", judge: expr, to: b.close'
    yaml = _swap(YAML, rule, rule + ", requires: [date]")
    agent, http = await _agent(yaml, http=_Http(delay=0.1), held=False)
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent.runtime.redirect, "b.confirm", "go")
        await anyio.sleep(0.03)
        await agent.turn("hello?")
    assert agent.runtime.state.outcome == "booked" and len(http.sent) == 1


async def test_recorded_call_with_a_taken_back_detail_replays_the_same() -> None:
    agent, _ = await _agent(_LOOK_FIRST, http=_Http(delay=0.1))
    await _cut(agent, "yes")
    await agent.turn("hello?")
    await _later(agent.runtime)
    assert agent.runtime.state.taken_back

    class _Same:
        async def complete(self, messages, **kwargs) -> str:
            return json.dumps(_said())

    report = await replay(agent.runtime.log, agent.runtime._pb, _Same())
    assert report.stable, report.diffs


async def test_what_cannot_be_undone_is_not_rewound() -> None:
    agent, _ = await _agent()
    rt = agent.runtime
    before = rt.log.version
    await rt.redirect("b.collect", "refused")
    assert rt.must_stand(before)  # the step that books was left
    rt.log.append(UtteranceEvent(role="user", text="no"))
    said = rt.log.version
    await rt.redirect("b.close", "moved")
    agent._last_turn = _TurnMark(user_version=said, started=time.monotonic())
    with rt._flight(None, "create_booking"):  # a webhook is booking
        await agent._rewind_unanswered_fragment()
    assert rt.state.checkpoint_id == "b.close"


@pytest.mark.parametrize("soft", [True, False])
async def test_older_correction_is_read_back_and_does_not_pass_as_agreed(
    soft: bool,
) -> None:
    said = {"no, the 7th": _said(date="2027-01-07"), "book it": _said("b.confirm")}
    yaml = _soft(YAML) if soft else YAML
    agent, http = await _agent(yaml, said, {"no, the 7th": 0.1}, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    _speak(rt, "Asha, on 5 January. Shall I book it?")
    await _cut(agent, "no, the 7th", 0.01)
    await agent.turn("book it")
    await _later(rt)
    assert rt.state.slots["date"].value == "2027-01-07" and rt.state.taken_back
    assert http.sent == []


async def test_older_line_does_not_undo_what_a_webhook_wrote_since() -> None:
    fix = {"no, the 7th": _said(date="2027-01-07")}
    agent, _ = await _agent(YAML, fix, {"no, the 7th": 0.1}, held=False)
    _write(agent.runtime, "date", "2027-01-05")
    await _cut(agent, "no, the 7th", 0.01)
    await _cut(agent, "hm", 0.01)
    _write(agent.runtime, "date", "2027-01-08")
    await _later(agent.runtime)
    assert agent.runtime.state.slots["date"].value == "2027-01-08"


@pytest.mark.parametrize("yaml", [_LOOK_FIRST, _LOOK_ON_ENTER])
async def test_host_that_waits_for_the_cut_off_reply_can_still_stop(yaml: str) -> None:
    """``aclose()`` used to return only once the booking was made."""
    stop = {"no, stop": _said("b.collect")}
    agent, http = await _agent(_refusable(yaml), stop, {}, _Http(delay=0.3))
    agent._talker._barrier_timeout = 0.01
    stream = agent.stream_turn("yes")
    assert (await anext(stream)).text  # the filler; the look-up is running
    with anyio.fail_after(0.1):
        await stream.aclose()
    await agent.turn("no, stop")
    await _later(agent.runtime)
    assert [name for name, _ in http.sent] == ["look"]


async def test_booking_goes_out_after_the_reply_was_cut_off() -> None:
    """Interrupting the agent is not refusing."""
    agent, http = await _agent(_LOOK_FIRST, http=_Http(delay=0.1))
    agent._talker._barrier_timeout = 0.01
    stream = agent.stream_turn("yes")
    await anext(stream)
    await stream.aclose()
    await _later(agent.runtime)
    assert [name for name, _ in http.sent] == ["look", "book"]
    assert agent.runtime.state.outcome == "booked"


async def test_changed_detail_is_not_replayed_after_a_token_refresh() -> None:
    yaml = _swap(
        YAML,
        "tools:\n",
        "middleware: {on_status: 401, refresh_with: refresh}\ntools:\n"
        "  - {id: refresh, method: POST, url: 'https://api.test/refresh',"
        " tier: reversible}\n",
    )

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

    http = _Http(during={"refresh": change}, status={"book": [401, 200]})
    agent, _ = await _agent(yaml, http=http)
    rt = agent.runtime
    await agent.turn("yes")
    assert [name for name, _ in http.sent] == ["book", "refresh"]
    _speak(rt, "6 January, right?")
    await agent.turn("yes")  # the request turned away for its token did nothing
    assert http.sent[2:] == [("book", "2027-01-06")]
    assert rt.state.outcome == "booked"


async def test_unsent_booking_is_not_announced_after_the_charge() -> None:
    charge = "  - {id: charge, method: POST, url: 'https://api.test/charge'}\n"
    yaml = _swap(YAML, "tools:\n", "tools:\n" + charge)
    yaml = _swap(
        yaml, "[{tool: create_booking}]", "[{tool: charge}, {tool: create_booking}]"
    )

    async def change() -> None:
        _write(agent.runtime, "date", "2027-01-06")

    agent, http = await _agent(yaml, http=_Http(during={"charge": change}))
    await agent.turn("yes")
    asked = await agent.turn("is it done?")
    assert [name for name, _ in http.sent] == ["charge"]
    assert "Booked" not in asked.text


# -- guards that no test held in place ---------------------------------------


async def test_two_webhooks_at_once_book_once() -> None:
    agent, http = await _agent(http=_Http(delay=0.05), held=False)
    _write(agent.runtime, "name", "Asha")
    _write(agent.runtime, "date", "2027-01-05")
    paid = ExternalEvent(kind="webhook", name="paid", payload={})
    async with anyio.create_task_group() as tg:
        tg.start_soon(agent.runtime.on_external, paid)
        await anyio.sleep(0.01)
        tg.start_soon(agent.runtime.on_external, paid)
    assert len(http.sent) == 1


_PAID = ExternalEvent(kind="webhook", name="paid", payload={})
_ONLY_PAID = _swap(
    HANDLER_ONLY, "name: {type: str, required: true", "name: {type: str, gate: hard"
)


async def _paid_while_judging(
    yaml: str, line: str, http: _Http | None = None, delay: float = 0.1
) -> tuple[PlaybookAgent, _Http]:
    """The webhook lands while ``line``, the answer to a read-back, is judged."""
    said = {"yes": _said("b.confirm"), "no, the 6th": _said(date="2027-01-06")}
    said["book it"] = said["yes"]
    slow = {"yes": delay, "no": delay, "no, the 6th": delay, "thanks": 0.3}
    agent, http = await _agent(yaml, said, slow, http, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", _DAY, "provisional")
    await rt.on_user_text("book it")  # now the engine asks for a "yes"
    _speak(rt, "Asha, 5 January, right?")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, line)
        await anyio.sleep(0.02)
        tg.start_soon(rt.on_external, _PAID)
        await anyio.sleep(0.02)
        if http.during:
            tg.start_soon(rt.on_user_text, "thanks")
    return agent, http


@pytest.mark.parametrize(
    "line, sent", [("yes", [("book", _DAY)]), ("no", []), ("no, the 6th", [])]
)
async def test_webhook_waits_for_the_yes_being_judged(line: str, sent: list) -> None:
    agent, http = await _paid_while_judging(_ONLY_PAID, line)
    assert http.sent == sent
    logged = [e.detail for e in agent.runtime.log.events if e.type == "degraded"]
    assert any("still need confirmation" in d for d in logged) is (not sent)


class _Instant(_Http):
    """Answers before anyone else gets a turn."""

    async def __call__(self, *, url: str, body=None, **kwargs):
        self.sent.append((url.rsplit("/", 1)[1], (body or {}).get("date")))
        return 200, {"id": "x"}


_CHARGE = "  - {id: charge, method: POST, url: 'https://api.test/charge'%s}\n"


def _charged(extra: str) -> str:
    if "irreversible" in extra:
        extra += ", requires: [name, date]"
    yaml = _swap(YAML, "tools:\n", "tools:\n" + _CHARGE % extra)
    return _swap(yaml, "[{tool: create", "[{tool: charge}, {tool: create")


@pytest.mark.parametrize("http", [_Http, _Instant])
@pytest.mark.parametrize(
    "yaml",
    [
        YAML,
        ON_ENTER_YAML,
        _LOOK_FIRST,
        _LOOK_ON_ENTER,
        # the look-up runs before the booking is marked as being sent
        _swap(
            _swap(YAML, "tools:\n", _LOOK_TOOL),
            "        pipeline: book\n",
            "        on_enter: [look]\n        pipeline: book\n",
        ),
        _charged(", tier: irreversible, run_once: true"),
    ],
    ids=["pipeline", "on_enter", "look", "look_enter", "look_apart", "charge_once"],
)
async def test_webhook_leaves_the_booking_to_the_step(yaml: str, http: type) -> None:
    """The "yes" being judged has the step send it: waiting would send it twice."""
    _, sent = await _paid_while_judging(yaml, "yes", http(delay=0.05))
    names = [name for name, _ in sent.sent]
    assert names.count("book") == 1 and names.count("charge") <= 1


@pytest.mark.parametrize("tier", ["", ", tier: irreversible"])
async def test_webhook_does_not_charge_again_beside_the_step(tier: str) -> None:
    """Its own text message waits for the date, but the step sends the charge."""
    sms = "  - {id: sms, method: POST, url: 'https://api.test/sms', "
    sms += "tier: irreversible, requires: [date]}\n"
    yaml = _swap(_charged(tier), "tools:\n", "tools:\n" + sms)
    own = "  - {id: own, steps: [{tool: charge}, {tool: sms}]}\nhandlers:\n"
    yaml = _swap(yaml, "handlers:\n", own)
    yaml = _swap(yaml, "webhook.paid, pipeline: book", "webhook.paid, pipeline: own")
    _, http = await _paid_while_judging(yaml, "yes", _Instant())
    assert [name for name, _ in http.sent] == ["charge", "book"]


async def test_webhook_books_once_though_the_caller_goes_on() -> None:
    async def nothing() -> None:
        ...

    http = _Http(delay=0.05, during={"book": nothing})
    _, http = await _paid_while_judging(_ONLY_PAID, "yes", http)
    assert http.sent == [("book", _DAY)]


async def test_webhook_gives_up_on_a_verdict_that_does_not_come(monkeypatch) -> None:
    monkeypatch.setattr(runtime_mod, "_JUDGE_WAIT_S", 0.05)
    _, http = await _paid_while_judging(_ONLY_PAID, "yes", delay=0.3)
    assert http.sent == []


@pytest.mark.parametrize("once", ["", "    run_once: true\n"])
async def test_webhook_during_the_steps_look_up_sends_nothing_twice(once: str) -> None:
    sms = (
        "  - {id: sms, method: POST, url: 'https://api.test/sms',"
        " tier: irreversible, requires: [date]}\n"
    )
    yaml = _swap(_LOOK_ON_ENTER, _LOOK_TOOL, _LOOK_TOOL + sms)
    yaml = _swap(yaml, "[look, create_booking]", "[look, create_booking, sms]")
    stored = "    store_response_as: booking\n"
    yaml = _swap(yaml, stored, once + stored)
    agent, http = await _agent(yaml, http=_Http(delay=0.05), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    paid = ExternalEvent(kind="webhook", name="paid", payload={})
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.02)
        tg.start_soon(rt.on_external, paid)
    assert sorted(name for name, _ in http.sent) == ["book", "look", "sms"]


class _Classifier:
    def __init__(self, allow: bool, during=None) -> None:
        self.allow, self.during = allow, during

    async def complete(self, messages, **kwargs) -> str:
        if self.during is not None:
            await self.during()
        return json.dumps(
            {
                "answers_permission": True,
                "agrees": self.allow,
                "changes_or_stops": not self.allow,
                "declines": not self.allow,
            }
        )


@pytest.mark.parametrize("requires, sent", [(True, 0), (False, 1)])
async def test_call_that_moved_during_the_check(requires: bool, sent: int) -> None:
    async def move() -> None:
        await rt._advance("b.collect", "webhook", [])

    yaml = ON_ENTER_YAML
    if not requires:  # as before `requires` existed: still sent
        yaml = _bare(yaml)
    rt, http = _rt(yaml, intercept_llm=_Classifier(True, move))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert len(http.calls) == sent


async def test_refused_booking_does_not_follow_the_steps_rule() -> None:
    yaml = _swap(YAML, '"pipeline.ok"', '"slots.name is not None"')
    rt, http = _rt(yaml, intercept_llm=_Classifier(False))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    said = await rt.redirect("b.confirm", "go")
    assert http.calls == [] and said == []
    assert rt.state.outcome is None and rt.state.checkpoint_id == "b.confirm"


@pytest.mark.parametrize("said", ["yes and um", "yes, and uh...", "ok, uh, and, um"])
def test_a_yes_that_is_still_going_on_is_not_one(said: str) -> None:
    assert not agrees(said)


@pytest.mark.parametrize("said", ["yes and thank you", "yes please and thank you"])
def test_a_yes_with_thanks_is_one(said: str) -> None:
    assert agrees(said)


# -- playbooks without `requires` --------------------------------------------

_HOOKED = _swap(
    _swap(
        _bare(YAML),
        "tools:\n",
        "tools:\n  - {id: receipt, method: POST, url: 'https://api.test/receipt'}\n",
    ),
    "handlers:\n  - {id: paid, on: webhook.paid, pipeline: book}\n",
    "  - {id: go, steps: [{tool: receipt, on: {ok: b.web}}]}\n"
    "  - {id: both, steps: [{tool: receipt}, {tool: create_booking}]}\n"
    "handlers:\n"
    "  - {id: go, on: webhook.go, pipeline: go}\n"
    "  - {id: both, on: webhook.both, pipeline: both}\n",
)
_HOOKED = _swap(
    _HOOKED,
    "      - id: close\n",
    "      - {id: web, terminal: true, say_verbatim: 'Paid, bye.', outcome: web}\n"
    "      - id: close\n",
)


async def test_webhook_sharing_a_tool_still_sends_its_other_requests() -> None:
    agent, http = await _agent(_HOOKED, http=_Http(delay=0.05), held=False)
    rt = agent.runtime
    both = ExternalEvent(kind="webhook", name="both", payload={})
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.02)
        tg.start_soon(rt.on_external, both)
    assert sorted(name for name, _ in http.sent) == ["book", "receipt"]


async def test_goodbye_does_not_wait_for_a_webhooks_other_request() -> None:
    yaml = _swap(
        _HOOKED, "        pipeline: book\n", "        on_enter: [create_booking]\n"
    )
    yaml = _swap(yaml, "        gate: hard\n", "        terminal: true\n")
    rules = yaml[
        yaml.index('        advance_when:\n          - {when: "pipeline.ok"') :
    ]
    yaml = _swap(yaml, "".join(rules.splitlines(keepends=True)[:2]), "")
    agent, http = await _agent(yaml, {"book": _said("b.confirm")}, held=False)
    rt = agent.runtime

    async def receipt() -> None:
        await anyio.sleep(0.4)

    http.during, http.delay = {"receipt": receipt}, 0.05
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    turn = asyncio.ensure_future(rt.on_user_text("book"))
    await asyncio.sleep(0.02)
    both = ExternalEvent(kind="webhook", name="both", payload={})
    hook = asyncio.ensure_future(rt.on_external(both))
    assert await asyncio.wait_for(turn, 0.2) == ["Booked for Asha."]
    await hook


async def test_webhook_logs_what_it_leaves_out() -> None:
    yaml = _swap(
        _HOOKED,
        "[{tool: receipt}, {tool: create_booking}]",
        "[{tool: receipt}, {tool: create_booking}, {tool: crm}]",
    )
    crm = "  - {id: crm, method: POST, url: 'https://api.test/crm'}\n"
    yaml = _swap(yaml, "tools:\n", "tools:\n" + crm)
    agent, http = await _agent(yaml, {"book": _said("b.confirm")}, held=False)
    rt = agent.runtime

    http.delay = 0.05
    both = ExternalEvent(kind="webhook", name="both", payload={})
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "book")
        await anyio.sleep(0.02)
        tg.start_soon(rt.on_external, both)
    assert sorted(name for name, _ in http.sent) == ["book", "receipt"]
    logged = [e.detail for e in rt.log.events if isinstance(e, DegradedEvent)]
    assert any("crm not sent" in detail for detail in logged)


async def test_caller_hears_the_webhook_that_ends_the_call() -> None:
    yaml = _swap(
        _HOOKED,
        "steps: [{tool: create_booking}]",
        "steps: [{tool: create_booking, on: {ok: b.close}}]",
    )
    go = _said("b.confirm")
    agent, _ = await _agent(yaml, {"book": go}, http=_Http(delay=0.1), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    heard: list[str] = []

    async def turn() -> None:
        heard.extend(await rt.on_user_text("book"))

    async def webhook() -> None:  # lands while the step's request is out
        rt.log.append(ExternalEvent(kind="webhook", name="x", payload={}))
        speech: list[str] = []
        await rt._advance("b.web", "pipeline", speech)
        rt._tell_waiting(speech)

    async with anyio.create_task_group() as tg:
        tg.start_soon(turn)
        await anyio.sleep(0.03)
        await webhook()
    assert rt.state.outcome == "web" and heard == ["Paid, bye."]


async def test_yes_to_the_recovery_line_in_chat_books_nothing(
    monkeypatch, tmp_path
) -> None:
    import importlib

    import superdialog.llm.litellm_provider as provider
    import superdialog.playbook as playbook

    http = _Http()

    class Down:
        def __init__(self, *args, **kwargs) -> None:
            self.calls = 0

        async def complete(self, *args, **kwargs):
            self.calls += 1
            first = _said(name="Asher", date="2027-01-05")
            text = json.dumps(first if self.calls == 1 else _said())
            return type("Reply", (), {"text": text})()

        async def stream(self, *args, **kwargs):
            raise RuntimeError("down")
            yield ""

    path = tmp_path / "book.yaml"
    path.write_text("initial: b.confirm\n" + YAML)
    typed = iter(["Asha, 5 January 2027", "yes", "quit"])
    monkeypatch.setattr(provider, "LitellmProvider", Down)
    monkeypatch.setattr(playbook, "httpx_http", http)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))
    chat = importlib.import_module("superdialog.cli.main")
    await chat._playbook_chat_loop(str(path), "x")
    assert http.sent == []


@pytest.mark.parametrize("heard", ["Are you", "Are you still there?"])
async def test_a_repeated_line_keeps_its_heard_text(heard: str) -> None:
    agent, _ = await _agent(_plain(YAML), held=False)
    _speak(agent.runtime, "Are you still there?")
    _speak(agent.runtime, "Are you still there?")
    agent.mark_interrupted(heard)
    last = agent.runtime.state.transcript[-1].text
    assert last == f"{heard} [interrupted by caller]"


@pytest.mark.parametrize("answer", ["yes", "no, stop"])
async def test_a_yes_while_collecting_needs_no_second_question(answer: str) -> None:
    go = {"advance": "b.confirm"}
    said = {
        "I am Asha": _said(name="Asha"),
        "the 5th": _said(date="2027-01-05"),
        "that is all": {**_said(), **go},
        answer: {**_said(), **go},
    }
    agent, http = await _agent(YAML, said, {"the 5th": 0.1}, held=False)
    await agent.turn("I am Asha")
    await _cut(agent, "the 5th", 0.01)
    await agent.turn("um please")
    await _later(agent.runtime)
    assert agent.runtime.state.taken_back
    await agent.turn("that is all")
    await agent.turn(answer)
    assert http.sent == ([("book", "2027-01-05")] if answer == "yes" else [])


async def _taken_back(yaml: str = _LOOK_FIRST, verdicts: dict | None = None):
    """On the booking step with settled details; "no, stop" during its first
    request."""
    agent, http = await _agent(yaml, verdicts, {}, _Http(delay=0.1), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    rt.log.append(
        SlotWriteEvent(key="date", value="2027-01-05", status="confirmed", by="tool")
    )
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.03)
        tg.start_soon(rt.on_user_text, "no, stop")
    assert rt.state.taken_back and len(http.sent) == 1
    return agent, http


async def test_the_new_yes_goes_to_the_tool_not_to_the_models_guess() -> None:
    rule = '          - {when: "pipeline.ok", judge: expr, to: b.close}\n'
    other = "          - {when: 'wants another day', judge: llm, to: b.collect}\n"
    yaml = _swap(_LOOK_FIRST, rule, rule + other)
    agent, http = await _taken_back(yaml, {"yes": _said("b.collect")})
    _speak(agent.runtime, "Shall I still book 5 January?")
    await agent.runtime.on_user_text("yes")
    assert http.sent[1:] == [("look", None), ("book", "2027-01-05")]
    assert agent.runtime.state.slots["date"].by == "tool"  # nothing new was given


async def test_a_line_made_before_the_stop_does_not_ask_for_the_yes() -> None:
    agent, http = await _taken_back()
    rt = agent.runtime
    _speak(rt, "5 January, right?", version=rt.state.taken_back - 2)
    await rt.on_user_text("yes")
    assert [name for name, _ in http.sent] == ["look"]


async def test_a_rewind_keeps_the_stop_and_undoes_a_yes() -> None:
    agent, _ = await _taken_back()
    rt = agent.runtime
    stopped = rt.state.taken_back
    await rt.rewind(stopped - 1, "caller_continued")
    assert rt.state.taken_back == stopped
    before = rt.state.version
    rt.log.append(AgreementEvent(given=True))
    assert not rt.state.taken_back
    await rt.rewind(before, "caller_continued")
    assert rt.state.taken_back == stopped


async def test_a_talked_over_greeting_takes_nothing_back() -> None:
    said = {"Asha, the 5th, book it": _said("b.confirm", name="Asha", date=_DAY)}
    agent, http = await _agent(_soft(YAML), said, {"hello": 0.1}, held=False)
    await _cut(agent, "hello", 0.01)
    await agent.turn("um")
    await _later(agent.runtime)
    await agent.turn("Asha, the 5th, book it")
    assert http.sent == [("book", _DAY)]


@pytest.mark.parametrize(
    "asked, late, given",
    [("date", 0, False), ("name, date", 0, True), ("name, date", 1, False)],
)
async def test_only_a_yes_to_all_details_agrees_again(
    asked: str, late: int, given: bool
) -> None:
    """``late``: the agent's line was made before the caller took it back."""
    agent, _ = await _agent(YAML, {"yes": _said()}, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha", "provisional")
    _write(rt, "date", _DAY, "provisional")
    note = f"Cannot move on yet — still need confirmation of: {asked}. Ask."
    rt.log.append(SteeringNoteEvent(text=note, kind="steer"))
    rt.log.append(AgreementEvent(given=False))
    _speak(rt, "5 January, right?", version=rt.state.version - late)
    await rt.on_user_text("yes")
    assert rt.state.slots["date"].status == "confirmed"
    assert bool(rt.state.taken_back) is not given


async def test_late_correction_after_a_yes_to_the_old_value_is_asked_about() -> None:
    yaml = _soft(_LOOK_FIRST)
    said = {"make it the 6th": _said(date="2027-01-06")}
    slow = {"make it the 6th": 0.15}
    agent, http = await _agent(yaml, said, slow, _Http(delay=0.2), held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", _DAY)
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "make it the 6th")
        await anyio.sleep(0.02)
        _speak(rt, "5 January, right?")
        tg.start_soon(rt.on_user_text, "yes")
        await anyio.sleep(0.02)
        rt.log.append(AgreementEvent(given=True))
        tg.start_soon(rt.redirect, "b.confirm", "go")
    assert [name for name, _ in http.sent if name == "book"] == []
    _speak(rt, "6 January, right?")
    await rt.on_user_text("yes")
    assert http.sent[-1] == ("book", "2027-01-06")


async def test_first_value_from_a_talked_over_line_needs_no_extra_question() -> None:
    said = {
        "Asha, the 5th": _said(name="Asha", date=_DAY),
        "book it": _said("b.confirm"),
    }
    agent, http = await _agent(_soft(YAML), said, {"Asha, the 5th": 0.1}, held=False)
    await _cut(agent, "Asha, the 5th", 0.01)
    await agent.turn("um")
    await _later(agent.runtime)
    await agent.turn("book it")
    assert http.sent == [("book", _DAY)]


@pytest.mark.parametrize("changed", ["2027-01-06", _DAY])
async def test_a_yes_does_not_cover_what_changed_while_it_was_judged(
    changed: str,
) -> None:
    agent, http = await _taken_back()
    rt = agent.runtime
    agent._director_timer._inner.delays["yes"] = 0.1  # type: ignore[attr-defined]
    _speak(rt, "5 January, right?")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "yes")
        await anyio.sleep(0.03)
        _write(rt, "date", changed)  # by a webhook, say
    booked = [body for name, body in http.sent if name == "book"]
    assert booked == ([_DAY] if changed == _DAY else [])
    _speak(rt, "6 January, right?")
    await rt.on_user_text("yes")
    assert ("book", changed) in http.sent


async def test_a_yes_to_a_call_back_does_not_send_the_booking() -> None:
    step = (
        "      - id: callback\n        goal: 'Arrange a call back'\n        on_failure: b.unbooked\n"
        "        slots: {phone: {type: str, required: true}}\n"
        "        on_enter: [call_back]\n"
    )
    tool = (
        "  - {id: call_back, method: POST, url: 'https://api.test/callback',"
        " tier: irreversible, requires: [phone]}\n"
    )
    yaml = _swap(_LOOK_FIRST, "      - id: close\n", step + "      - id: close\n")
    yaml = _swap(yaml, "tools:\n", "tools:\n" + tool)
    agent, http = await _taken_back(yaml, {"on 555": _said(phone="555")})
    rt = agent.runtime
    await rt.redirect("b.callback", "asked for a call")
    await agent.turn("on 555")
    await agent.turn("yes")
    assert [name for name, _ in http.sent] == ["look", "callback"]
    await rt.redirect("b.confirm", "back to the booking")
    await agent.turn("great, thanks")
    assert [name for name, _ in http.sent] == ["look", "callback"]
    rt.log.append(AgreementEvent(given=False))  # and a new "no" counts for both
    assert awaits_yes(rt._pb, rt._pb.tool("call_back"), rt.state)
    await agent.turn("hm")
    await agent.turn("yes")
    assert http.sent[2:] == [("look", None), ("book", _DAY)]


@pytest.mark.parametrize("spoken", [True, False])
async def test_no_then_okay_does_not_book_settled_details(spoken: bool) -> None:
    yaml = _swap(YAML, 'when: "agrees"', 'when: "caller agrees"')
    agent, http = await _agent(yaml, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", _DAY)
    _speak(rt, "Shall I book 5 January?")
    await rt.on_user_text("no, don't book it")
    if spoken:
        _speak(rt, "All right, I won't.")
    await rt.on_user_text("okay")
    assert http.sent == [] and rt.state.checkpoint_id == "b.collect"


async def test_refusal_while_the_step_asks_for_its_own_detail_counts() -> None:
    goal = '        goal: "Book it"\n'
    slots = "        slots: {phone: {type: str, required: true}}\n"
    said = {"it's 555 for the callback": _said(phone="555")}
    yaml = _swap(
        YAML,
        goal + "        on_failure: b.unbooked\n        gate: hard\n",
        goal + "        on_failure: b.unbooked\n" + slots,
    )
    agent, http = await _agent(yaml, said, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", _DAY)
    await rt.redirect("b.confirm", "go")
    await agent.turn("no wait, don't book it")
    await agent.turn("it's 555 for the callback")
    assert http.sent == []
    await agent.turn("yes")
    assert http.sent == [("book", _DAY)]


async def test_supervisor_cannot_redirect_to_the_step_it_is_on() -> None:
    yaml = _swap(YAML, '"pipeline.ok", judge: expr', '"done", judge: llm')
    agent, http = await _agent(yaml, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", _DAY)
    await rt.redirect("b.confirm", "go")
    again = SupervisorDecision(action="redirect", to_checkpoint="b.confirm")
    supervisor = Supervisor(_Director({}), Playbook.from_yaml(yaml))
    await supervisor.apply(rt, again)
    assert http.sent == [("book", _DAY)]


@pytest.mark.parametrize(
    ("retry", "status", "sent"),
    [(True, 409, 2), (False, 409, 1), (True, 500, 1), (False, 500, 1)],
)
async def test_failed_request_talked_over_is_sent_again_after_a_yes(
    retry: bool, status: int, sent: int
) -> None:
    """Not after a 5xx: that request may have gone through."""
    on = "{tool: create_booking, on: {failed: {retry: 1, on_exhaust: b.collect}}}"
    yaml = _swap(YAML, "{tool: create_booking}", on) if retry else YAML
    http = _Http(delay=0.3, status={"book": [status, 200]})
    agent, _ = await _agent(yaml, http=http)
    rt = agent.runtime
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "yes")
        await anyio.sleep(0.03)
        tg.start_soon(rt.on_user_text, "hello?")
    assert http.sent == [("book", _DAY)]
    await agent.turn("hm")
    await agent.turn("yes")
    assert http.sent == [("book", _DAY)] * sent


async def test_repeating_known_details_after_an_overlap_writes_nothing() -> None:
    said = {"what do you have?": _said(name="Asha", date=_DAY)}
    agent, _ = await _agent(YAML, said, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", _DAY)
    rt.log.append(AgreementEvent(given=False))
    before = rt.log.version
    await rt.on_user_text("what do you have?")
    new = [e for e in rt.log.events if (e.version or 0) > before]
    assert not any(isinstance(e, SlotWriteEvent) for e in new)


async def test_hello_at_pick_up_takes_nothing_back() -> None:
    goal = '        goal: "Get name and date"\n'
    yaml = _swap(_soft(YAML), "tools:\n", _LOOK_TOOL)
    yaml = _swap(yaml, goal, goal + "        on_enter: [look]\n")
    http = _Http(delay=0.1)
    director = _Director({})
    agent = PlaybookAgent(
        Playbook.from_yaml(yaml),
        talker_llm=_Talker("Hi!"),
        director_llm=director,
        http=http,
    )
    rt = director.runtime = agent.runtime
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.start)
        await anyio.sleep(0.03)
        tg.start_soon(rt.on_user_text, "hello?")
    assert [name for name, _ in http.sent] == ["look"] and not rt.state.taken_back


@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
async def test_refused_second_booking_is_not_announced(yaml: str) -> None:
    agent, http = await _agent(yaml)
    rt = agent.runtime
    await rt.on_user_text("yes")
    assert http.sent == [("book", _DAY)]
    agent, http = await _agent(
        _swap(yaml, "terminal: true\n        outcome: booked\n", "goal: 'More?'\n")
    )
    rt = agent.runtime
    await rt.on_user_text("yes")
    assert rt.state.checkpoint_id == "b.close"
    _write(rt, "date", "2027-01-06")
    rt._intercept_llm = _Classifier(False)
    await rt.redirect("b.confirm", "one more")
    await rt.on_user_text("go on")
    assert rt.state.checkpoint_id == "b.confirm" and http.sent == [("book", _DAY)]


async def test_a_refusal_logged_while_a_yes_is_judged_wins() -> None:
    rule = '          - {when: "pipeline.ok", judge: expr, to: b.close}\n'
    other = "          - {when: 'wants another day', judge: llm, to: b.collect}\n"
    yaml = _swap(_LOOK_FIRST, rule, rule + other)
    agent, http = await _taken_back(yaml, {"yes": _said("b.collect")})
    rt = agent.runtime
    agent._director_timer._inner.delays["yes"] = 0.1  # type: ignore[attr-defined]
    _speak(rt, "5 January, right?")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "yes")
        await anyio.sleep(0.03)
        rt.log.append(AgreementEvent(given=False))
    assert [name for name, _ in http.sent] == ["look"] and rt.state.taken_back
    assert rt.state.checkpoint_id == "b.confirm"  # and asks there


async def test_a_charge_that_worked_is_not_repeated_though_it_has_a_retry() -> None:
    charge = "tools:\n  - {id: charge, method: POST, url: 'https://api.test/charge'}\n"
    steps = "[{tool: charge, on: {failed: {retry: 1}}}, {tool: create_booking}]"
    yaml = _swap(YAML, "[{tool: create_booking}]", steps)
    agent, http = await _taken_back(_swap(yaml, "tools:\n", charge))
    await agent.turn("hm")
    await agent.turn("yes")
    assert [name for name, _ in http.sent] == ["charge"]


async def test_goodbye_step_goes_on_when_its_tool_is_refused() -> None:
    step = (
        "      - id: bye\n        goal: 'Say goodbye'\n        on_failure: b.unbooked\n"
        "        on_enter: [create_booking]\n        advance_when:\n"
        "          - {when: 'slots.name', judge: expr, to: b.sorry}\n"
        "      - {id: sorry, say_verbatim: 'Bye.', terminal: true}\n"
    )
    yaml = _swap(YAML, "      - id: close\n", step + "      - id: close\n")
    yaml += "interrupts: [{id: goodbye, when: 'says goodbye', to: b.bye}]\n"
    agent, http = await _agent(yaml, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", _DAY)
    rt._intercept_llm = _Classifier(False)
    await rt._advance("b.bye", "interrupt:goodbye", [])
    await rt._quiesce()
    assert rt.state.checkpoint_id == "b.sorry" and http.sent == []
