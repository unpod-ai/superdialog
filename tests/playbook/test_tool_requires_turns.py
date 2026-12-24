"""A guarded tool when an answer comes in pieces, is cut off, or overlaps a request.

Regression: merging the split-answer rewind and the second line spoken after an
advance let "No, I am not interested." + "Okay, thank you." book, and a "yes" to
a read-back the caller never heard. Turns go through ``PlaybookAgent``, as a
host drives them.
"""

import asyncio
import json

import anyio
import pytest

from superdialog.playbook import runtime as runtime_mod
from superdialog.playbook.agent import PlaybookAgent
from superdialog.playbook.events import (
    DegradedEvent,
    ExternalEvent,
    SlotWriteEvent,
    UtteranceEvent,
)
from superdialog.playbook.holds import agrees
from superdialog.playbook.models import Playbook
from superdialog.playbook.runtime import PlaybookRuntime
from superdialog.playbook.talker import RECOVERY_LINE
from tests.playbook.test_tool_requires import (
    ON_ENTER_YAML,
    YAML,
    _plain,
    _rt,
    _said,
    _speak,
    _swap,
    _write,
)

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
_REFUSE = '          - {when: "caller refuses", judge: llm, to: b.collect}\n'


def _refusable(yaml: str) -> str:
    rule = "judge: expr, to: b.close}\n"
    return _swap(yaml, rule, rule + _REFUSE)


class _Director:
    """The verdict on the caller's last line, after an optional delay."""

    def __init__(self, verdicts: dict, delays: dict | None = None) -> None:
        self.verdicts, self.delays = verdicts, delays or {}
        self.runtime: PlaybookRuntime | None = None

    async def complete(self, messages, **kwargs) -> str:
        assert self.runtime is not None
        last = next(
            m.text for m in reversed(self.runtime.state.transcript) if m.role == "user"
        )
        await anyio.sleep(self.delays.get(last, 0))
        return json.dumps(self.verdicts.get(last, _said()))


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


async def test_booking_waits_for_a_line_from_the_moment_it_is_logged() -> None:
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
    agent, _ = await _ready()
    await asyncio.gather(agent.turn("hmm"), agent.turn("um"))
    assert agent.runtime._judging == {}


@pytest.mark.parametrize("requires", [True, False])
async def test_a_line_cut_off_by_the_next_one_is_kept(requires: bool) -> None:
    agent, http = await _ready()
    if not requires:
        plain = _swap(YAML, "    requires: [name, date]\n", "")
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


@pytest.mark.parametrize("line, booked", [("wait, the 6th", 0), ("hello?", 1)])
@pytest.mark.parametrize("how", ["pipeline", "on_enter", "webhook"])
async def test_booking_waits_for_the_line_being_judged(
    how: str, line: str, booked: int
) -> None:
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


async def test_booking_does_not_wait_for_a_verdict_for_ever(monkeypatch) -> None:
    monkeypatch.setattr(runtime_mod, "_JUDGE_WAIT_S", 0.05)
    agent, http = await _agent(_LOOK_FIRST, {}, {"hello?": 0.5}, held=False)
    rt = agent.runtime
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "hello?")
        await anyio.sleep(0.01)
        with anyio.fail_after(0.3):
            await rt.redirect("b.confirm", "go")
        assert ("book", "2027-01-05") in http.sent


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
        return json.dumps({"allow": self.allow})


@pytest.mark.parametrize("requires, sent", [(True, 0), (False, 1)])
async def test_call_that_moved_during_the_check(requires: bool, sent: int) -> None:
    async def move() -> None:
        await rt._advance("b.collect", "webhook", [])

    yaml = ON_ENTER_YAML
    if not requires:  # as before `requires` existed: still sent
        yaml = _swap(yaml, "    requires: [name, date]\n", "")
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
        _swap(YAML, "    requires: [name, date]\n", ""),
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


async def test_webhook_logs_what_it_leaves_out_and_holds_nobody_up() -> None:
    yaml = _swap(
        _HOOKED,
        "[{tool: receipt}, {tool: create_booking}]",
        "[{tool: receipt}, {tool: create_booking}, {tool: crm}]",
    )
    crm = "  - {id: crm, method: POST, url: 'https://api.test/crm'}\n"
    yaml = _swap(yaml, "tools:\n", "tools:\n" + crm)
    agent, http = await _agent(yaml, {"book": _said("b.confirm")}, held=False)
    rt = agent.runtime

    async def receipt() -> None:
        await anyio.sleep(0.3)

    http.during, http.delay = {"receipt": receipt}, 0.05
    both = ExternalEvent(kind="webhook", name="both", payload={})
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.02)
        tg.start_soon(rt.on_external, both)
        await anyio.sleep(0.05)
        with anyio.fail_after(0.1):  # not until the receipt is through
            await rt.on_user_text("thanks")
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
