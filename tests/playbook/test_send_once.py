"""An irreversible tool goes out once per set of details.

Regression: a side question, a second webhook or a retry after a timeout sent
the same booking again, and a request nobody answered was reported as failed.
"""

import anyio
import httpx
import pytest

from superdialog.playbook import toolexec
from superdialog.playbook.events import (
    AgreementEvent,
    EventLog,
    ExternalEvent,
    RevertEvent,
)
from superdialog.playbook.models import Playbook
from superdialog.playbook.render import render_view
from superdialog.playbook.state import ConversationState
from tests.playbook.test_tool_requires import (
    ON_ENTER_YAML,
    YAML,
    _rt,
    _swap,
    _write,
)

PAID = ExternalEvent(kind="webhook", name="paid", payload={})


def _restored(log: EventLog) -> EventLog:
    """``log`` as a host would load it again."""
    out = EventLog()
    for e in log.events:
        data = {**e.model_dump(mode="json"), "version": 0}
        out.append(type(e).model_validate(data))
    return out


SORRY = """          - id: sorry
            say_verbatim: "I could not confirm that."
            terminal: true
            outcome: unconfirmed
"""


def _with_failure_step(yaml: str) -> str:
    yaml = _swap(
        yaml,
        "      - id: close\n",
        SORRY[4:].replace("\n    ", "\n") + "      - id: close\n",
    )
    return _swap(
        yaml,
        "        gate: hard\n",
        "        gate: hard\n        on_failure: b.sorry\n",
    )


RETRY_YAML = _with_failure_step(
    _swap(
        YAML,
        "[{tool: create_booking}]",
        "[{tool: create_booking, on: {failed: {retry: 2, on_exhaust: b.collect}}}]",
    )
)


class ConnectError(Exception):
    """Named as in httpx: the request never left."""


class ReadError(Exception):
    """Named as in httpx: the connection was lost after sending."""


class Http:
    """Answers with a status, or raises, in turn; then 200."""

    def __init__(self, *answers: int | Exception) -> None:
        self.answers, self.sent = list(answers), []

    async def __call__(self, *, method, url, headers, body, timeout):
        self.sent.append(url.rsplit("/", 1)[-1])
        answer = self.answers.pop(0) if self.answers else 200
        if isinstance(answer, Exception):
            raise answer
        return answer, {"id": f"b{len(self.sent)}"}


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch) -> None:
    monkeypatch.setattr(toolexec, "_backoff", lambda attempt: 0)


async def _booking(yaml: str = YAML, http: Http | None = None, **kw):
    """In the booking step with both details agreed to."""
    http = http or Http()
    rt, _ = _rt(yaml, http=http, **kw)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    return rt, http


# -- no answer: neither done nor failed -------------------------------------


@pytest.mark.parametrize("answer", [TimeoutError(), ReadError(), 504, 500, 0])
@pytest.mark.parametrize("on_enter", [False, True])
async def test_no_answer_is_not_sent_again(answer, on_enter: bool) -> None:
    yaml = _with_failure_step(ON_ENTER_YAML) if on_enter else RETRY_YAML
    rt, http = await _booking(yaml, Http(answer))
    assert http.sent == ["book"]
    assert rt.state.outcome == "unconfirmed"  # not `on_exhaust`, not "booked"
    assert (
        "'create_booking' was sent but no answer"
        in (render_view(rt._pb, rt.state).messages[0]["content"])
    )


async def test_without_on_failure_the_authors_failure_route_is_taken() -> None:
    yaml = _swap(RETRY_YAML, "        on_failure: b.sorry\n", "")
    rt, http = await _booking(yaml, Http(504))
    assert http.sent == ["book"] and rt.state.checkpoint_id == "b.collect"
    await rt.redirect("b.confirm", "try again")
    assert http.sent == ["book"] and not rt.state.ended


NEVER_LEFT = UnicodeEncodeError("ascii", "é", 0, 1, "header")


@pytest.mark.parametrize("answer", [ConnectError(), NEVER_LEFT, 409, 422])
async def test_known_failure_may_be_retried(answer) -> None:
    rt, http = await _booking(RETRY_YAML, Http(answer))
    assert http.sent == ["book", "book"]
    assert rt.state.outcome == "booked" and not rt.state.unsure_tools


async def test_lost_connection_is_still_retried_for_other_tools() -> None:
    yaml = _swap(YAML, "tier: irreversible", "tier: compensable")
    rt, http = await _booking(yaml, Http(ReadError()))
    assert http.sent == ["book", "book"] and rt.state.outcome == "booked"


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://api.test/book")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError("bad", request=request, response=response)


@pytest.mark.parametrize(
    "error, unknown",
    [
        (TimeoutError(), True),
        (ConnectionResetError(), True),
        (httpx.ReadError("lost"), True),
        (httpx.ConnectError("refused"), False),
        (ValueError("no"), False),
        (_http_error(503), True),
        (_http_error(409), False),
    ],
)
async def test_python_tool_without_an_answer(error, unknown: bool) -> None:
    yaml = _swap(_with_failure_step(YAML), "method: POST\n", "type: python\n")

    async def book(args, state):
        raise error

    rt, _ = await _booking(yaml, python_tools={"create_booking": book})
    assert rt.state.unsure_tools == ({"create_booking"} if unknown else set())


async def test_a_run_cut_off_while_sending_is_not_repeated() -> None:
    """The host gave up on us mid-request: it may have gone through."""

    class Hangs(Http):
        async def __call__(self, **kw):
            await super().__call__(**kw)
            await anyio.sleep_forever()

    http = Hangs()
    rt, _ = _rt(RETRY_YAML, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    with anyio.move_on_after(0.05):
        await rt.redirect("b.confirm", "go")
    assert rt.state.unsure_tools == {"create_booking"}
    assert (await rt.rewind(1, "undo", confirmed=True)).status == "refused"
    assert not rt._executor.cut_off  # logged, and only once
    rt.load_log(_restored(rt.log))
    await rt.redirect("b.confirm", "again")
    assert http.sent == ["book"] and rt.state.outcome == "unconfirmed"


async def test_no_rewind_over_a_request_that_may_have_gone_through() -> None:
    yaml = _swap(RETRY_YAML, "on_failure: b.sorry", "on_failure: b.collect")
    rt, _ = await _booking(yaml, Http(504))
    assert (await rt.rewind(1, "undo", confirmed=True)).status == "refused"


# -- done: the earlier result stands ----------------------------------------


async def test_back_from_a_side_question_does_not_book_twice() -> None:
    yaml = _swap(YAML, '"pipeline.ok"', '"pipeline.ok and slots.done"')
    yaml = _swap(yaml, "slots:\n", "slots:\n          done: {type: bool}\n")
    rt, http = await _booking(yaml)
    first = rt.state.tool_results["booking"].data
    await rt._advance("b.collect", "llm:0", [])
    await rt.redirect("b.confirm", "back")
    assert http.sent == ["book"]
    assert rt.state.tool_results["pipeline"].ok  # this visit's, not the old one
    assert rt.state.tool_results["booking"].data == first


async def test_second_webhook_and_a_loosely_repeated_name_do_not_book_twice() -> None:
    rt, http = _rt(YAML, http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    _write(rt, "name", " asha")
    await rt.on_external(PAID.model_copy())
    assert http.sent == ["book"]


async def test_changed_details_are_a_new_booking() -> None:
    rt, http = _rt(YAML, http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    for date in ("2027-01-05", "2027-01-06", "2027-01-05"):
        _write(rt, "date", date)
        await rt.on_external(PAID.model_copy())
    assert http.sent == ["book", "book"]


@pytest.mark.parametrize("same", [True, False])
async def test_run_once_does_not_pass_new_details_off_as_booked(same: bool) -> None:
    yaml = _swap(YAML, "tier: irreversible", "run_once: true\n    tier: irreversible")
    rt, http = _rt(yaml, http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    if not same:
        _write(rt, "date", "2027-01-06")
    said = await rt.redirect("b.confirm", "go")
    assert http.sent == ["book"]
    assert (rt.state.outcome == "booked") is same and (
        "Booked for Asha." in said
    ) is same


async def test_a_rewind_does_not_forget_what_was_sent() -> None:
    rt, http = _rt(YAML, http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    before = rt.state.version
    await rt.on_external(PAID)
    end = rt.state.version
    rt.log.append(
        RevertEvent(superseded_from=before + 1, superseded_to=end, reason="x")
    )
    log = _restored(rt.log)  # and so does a session restored from its log
    assert ConversationState.fold(log).sent.keys() == rt.state.sent.keys()
    await rt.on_external(PAID.model_copy())
    assert http.sent == ["book"]


def _cancellable(cancel_tier: str = "") -> str:
    """The booking, with a webhook that cancels it."""
    yaml = _swap(
        YAML, "tier: irreversible", "tier: irreversible\n    compensate: cancel"
    )
    yaml = _swap(
        yaml,
        "pipelines:\n",
        f"  - {{id: cancel, method: POST, url: 'https://api.test/cancel'{cancel_tier}}}\n"
        "pipelines:\n  - {id: undo, steps: [{tool: cancel}]}\n",
    )
    return _swap(
        yaml,
        "handlers:\n",
        "handlers:\n  - {id: off, on: webhook.off, pipeline: undo}\n",
    )


OFF = ExternalEvent(kind="webhook", name="off", payload={})
CANCEL_ONCE = ", tier: irreversible, requires: [name, date]"


@pytest.mark.parametrize("cancel_tier", ["", CANCEL_ONCE])
async def test_booked_and_cancelled_in_turn(cancel_tier: str) -> None:
    yaml = _cancellable(cancel_tier).replace("required: true}", "gate: soft}")
    rt, http = _rt(yaml, http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    for event in (PAID, OFF, PAID, OFF):
        await rt.on_external(event.model_copy())
    assert http.sent == ["book", "cancel", "book", "cancel"]


async def test_cancelling_one_booking_leaves_the_other_one_sent() -> None:
    rt, http = _rt(_cancellable(), http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    for date in ("2027-01-05", "2027-01-06"):
        _write(rt, "date", date)
        await rt.on_external(PAID.model_copy())
    await rt.on_external(OFF)  # the 6th
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID.model_copy())
    assert http.sent == ["book", "book", "cancel"]
    _write(rt, "date", "2027-01-06")
    await rt.on_external(PAID.model_copy())
    assert http.sent == ["book", "book", "cancel", "book"]


async def test_cancelling_after_the_details_moved_on_frees_the_latest() -> None:
    rt, http = _rt(_cancellable(), http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    _write(rt, "date", "2027-01-06")  # wanted instead, not booked yet
    await rt.on_external(OFF)
    assert http.sent == ["book", "cancel"] and not rt.state.sent


async def test_cancel_and_rebook_in_one_pipeline_books_again() -> None:
    yaml = _swap(
        _cancellable(),
        "undo, steps: [{tool: cancel}]",
        "undo, steps: [{tool: cancel}, {tool: create_booking}]",
    )
    rt, http = _rt(yaml, http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    await rt.on_external(OFF)
    assert http.sent == ["book", "cancel", "book"]
    assert rt.state.tool_results["booking"].data == {"id": "b3"}


@pytest.mark.parametrize("webhook", [True, False])
async def test_a_run_cancelled_after_the_booking_does_not_book_again(
    webhook: bool,
) -> None:
    class SlowSms(Http):
        async def __call__(self, **kw):
            answer = await super().__call__(**kw)
            if self.sent[-1] == "sms":
                await anyio.sleep_forever()
            return answer

    yaml = _swap(
        YAML, "[{tool: create_booking}]", "[{tool: create_booking}, {tool: sms}]"
    )
    yaml = _swap(
        yaml, "tools:\n", "tools:\n  - {id: sms, url: 'https://api.test/sms'}\n"
    )
    http = SlowSms()
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    for _ in range(2):
        with anyio.move_on_after(0.05):
            if webhook:
                await rt.on_external(PAID.model_copy())
            else:
                await rt.redirect("b.confirm", "go")
    assert http.sent == ["book", "sms", "sms"]


@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
async def test_a_detail_changed_while_sending_is_not_announced_as_booked(
    yaml: str,
) -> None:
    class Changed(Http):
        async def __call__(self, **kw):
            _write(rt, "date", "2027-01-06")
            return await super().__call__(**kw)

    http = Changed()
    rt, _ = _rt(_with_failure_step(yaml), http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    said = await rt.redirect("b.confirm", "go")
    assert http.sent == ["book"] and rt.state.outcome == "unconfirmed"
    assert "Booked for Asha." not in said


async def test_a_detail_changed_while_sending_does_not_start_the_run_over() -> None:
    """The booking stands, though its `failed` branch says to send it again."""

    class Changed(Http):
        async def __call__(self, **kw):
            _write(rt, "date", f"2027-01-0{6 + len(self.sent)}")
            return await super().__call__(**kw)

    yaml = _swap(
        RETRY_YAML,
        "on_exhaust: b.collect}}}]",
        "on_exhaust: b.collect}}}, {tool: sms}]",
    )
    sms = "{id: sms, method: POST, url: 'https://api.test/sms', requires: [date]"
    yaml = _swap(yaml, "tools:\n", f"tools:\n  - {sms}, tier: irreversible}}\n")
    http = Changed()
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["book"] and rt.state.outcome == "unconfirmed"


async def test_middleware_does_not_replay_a_request_without_an_answer() -> None:
    yaml = _swap(
        YAML,
        "tools:\n",
        "middleware: {on_status: 503, refresh_with: refresh}\n"
        "tools:\n  - {id: refresh, url: 'https://api.test/refresh'}\n",
    )
    _, http = await _booking(yaml, Http(503))
    assert http.sent == ["book"]


@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
async def test_step_entered_while_a_webhook_is_booking_uses_its_result(
    yaml: str,
) -> None:
    class Slow(Http):
        async def __call__(self, **kw):
            await anyio.sleep(0.03)
            return await super().__call__(**kw)

    rt, http = _rt(_with_failure_step(yaml), http=Slow())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_external, PAID)
        await anyio.sleep(0.01)
        tg.start_soon(rt.redirect, "b.confirm", "go")
    assert http.sent == ["book"] and rt.state.outcome == "booked"


def test_compensate_still_needs_a_risky_tier() -> None:
    yaml = _swap(YAML, "    tier: irreversible\n    requires: [name, date]\n", "")
    yaml = _swap(yaml, "store_response_as: booking", "compensate: create_booking")
    with pytest.raises(ValueError, match="compensate requires tier"):
        Playbook.from_yaml(yaml)


# -- cancelled, or in doubt, or already done: what the step may still do -----


class SlowSms(Http):
    """The text message after the request takes a while."""

    async def __call__(self, **kw):
        answer = await super().__call__(**kw)
        if self.sent[-1] == "sms":
            await anyio.sleep(0.1)
        return answer


SMS = "  - {id: sms, method: POST, url: 'https://api.test/sms'}\n"
OPEN_YAML = _swap(  # the booking step stays open once it has booked
    _cancellable(), 'when: "pipeline.ok", judge: expr', 'when: "bye", judge: llm'
)


async def _booked_by_webhook(yaml: str, http: Http | None = None, **kw):
    http = http or Http()
    rt, _ = _rt(yaml, http=http, **kw)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID.model_copy())
    assert http.sent == ["book"]
    return rt, http


def _cancel_then_sms() -> str:
    yaml = _swap(_cancellable(), "[{tool: cancel}]", "[{tool: cancel}, {tool: sms}]")
    return _swap(yaml, "tools:\n", "tools:\n" + SMS)


async def test_back_from_cancelling_the_step_asks_before_it_books_again() -> None:
    rt, http = await _booking(OPEN_YAML)
    await rt.on_external(OFF)
    await rt.redirect("b.collect", "aside")
    await rt.redirect("b.confirm", "and back")
    assert http.sent == ["book", "cancel"]
    assert "Do not perform" in (rt.state.steering_note or "")
    rt.log.append(AgreementEvent(given=True, tools=["create_booking"]))
    await rt.redirect("b.confirm", "yes")
    assert http.sent == ["book", "cancel", "book"]


async def test_new_booking_waits_for_a_cancellation_under_way() -> None:
    rt, http = await _booked_by_webhook(_cancel_then_sms(), SlowSms())
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_external, OFF)
        await anyio.sleep(0.03)
        _write(rt, "date", "2027-01-06")
        tg.start_soon(rt.on_external, PAID.model_copy())
    await rt.on_external(PAID.model_copy())  # the 6th was not the one cancelled
    assert http.sent == ["book", "cancel", "sms", "book"]


@pytest.mark.parametrize("cut_at", ["cancel", "sms"])
async def test_a_cancellation_is_remembered_when_the_host_gives_up(cut_at) -> None:
    class Slow(Http):
        async def __call__(self, **kw):
            answer = await super().__call__(**kw)
            if self.sent[-1] == cut_at:
                await anyio.sleep_forever()
            return answer

    rt, http = await _booked_by_webhook(_cancel_then_sms(), Slow())
    with anyio.move_on_after(0.03):
        await rt.on_external(OFF)
    said = await rt.redirect("b.confirm", "go")
    assert "Booked for Asha." not in said and rt.state.outcome != "booked"
    assert http.sent.count("book") == 1


@pytest.mark.parametrize("tier", ["", CANCEL_ONCE])
@pytest.mark.parametrize("answer, booked", [(TimeoutError(), False), (409, True)])
async def test_booking_is_in_doubt_after_an_unanswered_cancellation(
    tier: str, answer, booked: bool
) -> None:
    yaml = _cancellable(tier).replace("required: true}", "gate: soft}")
    rt, http = await _booked_by_webhook(yaml, Http(200, answer))
    await rt.on_external(OFF)
    said = await rt.redirect("b.confirm", "book it after all")
    assert http.sent == ["book", "cancel"]
    assert ("Booked for Asha." in said) is booked


async def test_booking_without_an_answer_can_be_cancelled_again() -> None:
    http = Http(200, 200, TimeoutError())
    yaml = _cancellable(CANCEL_ONCE).replace("required: true}", "gate: soft}")
    rt, _ = await _booked_by_webhook(yaml, http)
    for event in (OFF, PAID, OFF):
        await rt.on_external(event.model_copy())
    assert http.sent == ["book", "cancel", "book", "cancel"]


@pytest.mark.parametrize("run_once", [True, False])
@pytest.mark.parametrize("yaml", [YAML, ON_ENTER_YAML])
async def test_no_new_question_about_a_booking_already_made(
    yaml: str, run_once: bool
) -> None:
    if run_once:
        yaml = _swap(
            yaml, "tier: irreversible", "run_once: true\n    tier: irreversible"
        )
    rt, http = await _booked_by_webhook(yaml)
    rt.log.append(AgreementEvent(given=False))
    await rt.redirect("b.confirm", "paid")
    assert http.sent == ["book"] and rt.state.outcome == "booked"


async def test_step_that_would_charge_again_still_asks() -> None:
    charge = "  - {id: charge, method: POST, url: 'https://api.test/charge'}\n"
    steps = "[{tool: charge}, {tool: create_booking}]"
    yaml = _swap(OPEN_YAML, "[{tool: create_booking}]", steps)
    yaml = _swap(yaml, "tools:\n", "tools:\n" + charge)
    rt, http = await _booking(yaml)
    assert http.sent == ["charge", "book"]
    rt.log.append(AgreementEvent(given=False))
    await rt.redirect("b.collect", "no, wait")
    await rt.redirect("b.confirm", "back")
    assert http.sent == ["charge", "book"]
    assert "Do not perform" in (rt.state.steering_note or "")
    await rt.redirect("b.collect", "leave it")
    assert "NOT done" not in str(rt.state.steering_note)  # it was booked


async def test_unknown_result_is_not_called_not_done() -> None:
    yaml = _swap(RETRY_YAML, "on_failure: b.sorry", "on_failure: b.collect")
    rt, http = await _booking(yaml, Http(TimeoutError()))
    rt.log.append(AgreementEvent(given=False))
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["book"] and rt.state.checkpoint_id == "b.collect"
    prompt = render_view(rt._pb, rt.state).messages[0]["content"]
    assert "Result unknown" in prompt and "NOT done" not in prompt


async def test_unknown_on_enter_result_stops_the_step_before_its_pipeline() -> None:
    yaml = _with_failure_step(ON_ENTER_YAML)
    yaml = _swap(
        yaml, "        gate: hard\n", "        gate: hard\n        pipeline: tell\n"
    )
    yaml = _swap(yaml, "tools:\n", "tools:\n" + SMS)
    tell = "  - {id: tell, steps: [{tool: sms, on: {ok: b.close}}]}\n"
    yaml = _swap(yaml, "pipelines:\n", "pipelines:\n" + tell)
    rt, http = await _booking(yaml, Http(TimeoutError()))
    assert http.sent == ["book"] and rt.state.outcome == "unconfirmed"


async def test_webhook_that_books_during_a_slow_check_is_not_repeated() -> None:
    class Classifier:
        async def complete(self, messages, **kw):
            await anyio.sleep(0.05)
            refused = "Action: notify" in messages[0]["content"]
            return '{"allow": false}' if refused else '{"allow": true}'

    yaml = _swap(
        YAML, "        gate: hard\n", "        gate: hard\n        on_enter: [notify]\n"
    )
    notify = SMS.replace("sms", "notify").replace("}", ", tier: irreversible}")
    yaml = _swap(yaml, "tools:\n", "tools:\n" + SMS + notify)
    paid = "  - {id: paid, steps: [{tool: create_booking}, {tool: sms}]}\n"
    yaml = _swap(yaml, "pipelines:\n", "pipelines:\n" + paid)
    yaml = _swap(
        yaml, "on: webhook.paid, pipeline: book", "on: webhook.paid, pipeline: paid"
    )
    http = SlowSms()
    rt, _ = _rt(yaml, http=http, intercept_llm=Classifier())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.075)  # the second check of `notify`
        tg.start_soon(rt.on_external, PAID)
    assert http.sent == ["book", "sms"] and rt.state.outcome == "booked"


def test_booking_may_not_change_the_details_it_requires() -> None:
    yaml = _swap(
        YAML, "tier: irreversible", "tier: irreversible\n    slot_updates: {date: day}"
    )
    with pytest.raises(ValueError, match="slot_updates changes"):
        Playbook.from_yaml(yaml)


async def test_stop_said_while_cancelling_holds_back_the_new_booking() -> None:
    """The booking was freed inside this run, which the log does not show yet."""

    class Stopped(Http):
        async def __call__(self, **kw):
            answer = await super().__call__(**kw)
            if self.sent[-1] == "cancel":
                rt.log.append(AgreementEvent(given=False))
            return answer

    steps = "[{tool: cancel}, {tool: create_booking}]"
    again = f"  - {{id: again, steps: {steps}}}\n"
    yaml = _swap(_cancellable(), "pipelines:\n", "pipelines:\n" + again)
    yaml = _swap(yaml, "        pipeline: book\n", "        pipeline: again\n")
    rt, http = await _booked_by_webhook(yaml, Stopped())
    await rt.redirect("b.confirm", "book it anew")
    assert http.sent == ["book", "cancel"]


async def test_new_booking_waits_for_a_cancelling_step() -> None:
    class SlowCancel(Http):
        async def __call__(self, **kw):
            answer = await super().__call__(**kw)
            if self.sent[-1] == "cancel":
                await anyio.sleep(0.05)
            return answer

    undo = "      - {id: undo, on_enter: [cancel]}\n      - id: close\n"
    yaml = _swap(_cancellable(), "      - id: close\n", undo)
    rt, http = await _booked_by_webhook(yaml, SlowCancel())
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.undo", "cancel it")
        await anyio.sleep(0.01)
        _write(rt, "date", "2027-01-06")
        tg.start_soon(rt.on_external, PAID.model_copy())
    await rt.on_external(PAID.model_copy())  # the 6th was not the one cancelled
    assert http.sent == ["book", "cancel", "book"]


async def test_booking_that_never_left_does_not_repeat_the_cancellation() -> None:
    http = Http(200, 200, *[ConnectError()] * 3)
    yaml = _cancellable(CANCEL_ONCE).replace("required: true}", "gate: soft}")
    rt, _ = await _booked_by_webhook(yaml, http)
    for event in (OFF, PAID, OFF):
        await rt.on_external(event.model_copy())
    assert http.sent == ["book", "cancel", "book", "book", "book"]
