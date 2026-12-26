"""An irreversible tool goes out once per set of details.

Regression: a side question, a second webhook or a retry after a timeout sent
the same booking again, and a request nobody answered was reported as failed.
"""

from functools import partial

import anyio
import httpx
import pytest

from superdialog.playbook import toolexec
from superdialog.playbook.events import (
    AdvanceEvent,
    AgreementEvent,
    EventLog,
    ExternalEvent,
    RevertEvent,
    ToolCallEvent,
)
from superdialog.playbook.holds import awaits_yes, script_untrue
from superdialog.playbook.models import Playbook
from superdialog.playbook.render import render_view
from superdialog.playbook.runtime import PlaybookRuntime
from superdialog.playbook.state import ConversationState
from tests.playbook.test_intercept import _AllowLLM
from tests.playbook.test_tool_requires import (
    ON_ENTER_YAML,
    YAML,
    _hear,
    _rt,
    _said,
    _speak,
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


def _with_failure_step(yaml: str) -> str:
    """The shared ``on_failure`` step, with something to say and an outcome."""
    return _swap(
        yaml,
        "      - id: unbooked\n",
        '      - id: unbooked\n        say_verbatim: "I could not confirm that."\n'
        "        outcome: unconfirmed\n",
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


@pytest.fixture(autouse=True)
def _keeps_agreeing(monkeypatch) -> None:
    """The caller agrees to every attempt, also in the tests where nobody speaks.
    That one go-ahead covers one attempt is tested in test_permission.py."""
    ask = PlaybookRuntime._ask_permission

    async def agreed(self, *args):
        verdict = await ask(self, *args)
        yes = {"answers_permission": True, "agrees": True, "changes_or_stops": False}
        return yes if verdict is None else verdict

    monkeypatch.setattr(PlaybookRuntime, "_ask_permission", agreed)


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
        "No answer came back to 'create_booking' (name: Asha, date: 2027-01-05)"
        in (render_view(rt._pb, rt.state).messages[0]["content"])
    )


async def test_webhook_booking_without_an_answer_takes_the_failure_route() -> None:
    rt, http = _rt(RETRY_YAML, http=Http(504))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    assert http.sent == ["book"] and rt.state.checkpoint_id == "b.collect"
    await rt.redirect("b.confirm", "try again")
    assert http.sent == ["book"] and rt.state.outcome == "unconfirmed"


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
    yaml = _swap(RETRY_YAML, "on_failure: b.unbooked", "on_failure: b.collect")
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
        _hear(rt, "yes, that day")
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
        _hear(rt, "yes, do that")
        await rt.on_external(event.model_copy())
    assert http.sent == ["book", "cancel", "book", "cancel"]


class Server(Http):
    """Answers a known Idempotency-Key with its first answer, and does nothing."""

    def __init__(self, *answers: int | Exception) -> None:
        super().__init__(*answers)
        self.keys: dict[str, tuple] = {}
        self.booked = 0

    async def __call__(self, *, method, url, headers, body, timeout):
        key = headers["Idempotency-Key"]
        if key not in self.keys:
            kw = {"headers": headers, "body": body, "timeout": timeout}
            answer = await super().__call__(method=method, url=url, **kw)
            self.keys[key] = answer
            self.booked += 1 if url.endswith("book") else -1
        return self.keys[key]


def _cancel_by_id(cancel_tier: str = "") -> str:
    body = "/cancel', body: {id: '{{ results.booking.data.id }}'}"
    yaml = _swap(_cancellable(cancel_tier), "/cancel'", body)
    return yaml.replace("required: true}", "gate: soft}")


@pytest.mark.parametrize("cancel_tier", ["", CANCEL_ONCE])
@pytest.mark.parametrize("rewind", [False, True])
async def test_booking_the_same_again_is_new_to_the_server(
    cancel_tier: str, rewind: bool
) -> None:
    server = Server()
    yaml = _cancel_by_id(cancel_tier)
    rt, _ = _rt(yaml, http=server)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    start = rt.state.version
    for event, booked in ((PAID, 1), (OFF, 0), (PAID, 1), (OFF, 0), (PAID, 1)):
        _hear(rt, "yes, do that")
        await rt.on_external(event.model_copy())
        assert server.booked == booked
        if rewind and event is OFF:
            span = {"superseded_from": start + 1, "superseded_to": rt.state.version}
            rt.log.append(RevertEvent(**span))


async def _on_server(yaml: str, server: Server, *steps: ExternalEvent | str) -> None:
    """Webhooks, and dates to change to, in turn."""
    rt, _ = _rt(yaml, http=server)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    for step in steps:
        if isinstance(step, str):
            _write(rt, "date", step)
            continue
        _hear(rt, "yes, do that")
        await rt.on_external(step.model_copy())


@pytest.mark.parametrize("tier", ["irreversible", "compensable"])
async def test_a_refused_cancellation_makes_no_second_booking(tier: str) -> None:
    server = Server(200, 409)
    yaml = _swap(_cancel_by_id(), "tier: irreversible", f"tier: {tier}")
    await _on_server(yaml, server, PAID, OFF, PAID)
    assert server.sent == ["book", "cancel"]  # the second booking was a repeat


@pytest.mark.parametrize("tier", ["irreversible", "compensable"])
async def test_cancelling_one_booking_keeps_the_key_of_the_other(tier: str) -> None:
    server = Server()
    yaml = _swap(_cancel_by_id(), "tier: irreversible", f"tier: {tier}")
    await _on_server(yaml, server, PAID, "2027-01-06", PAID, OFF, "2027-01-05", PAID)
    assert server.sent == ["book", "book", "cancel"]


def _cancel_by_name() -> str:
    body = "/cancel', body: {name: '{{ slots.name }}'}"
    return _swap(_cancellable(), "/cancel'", body).replace(
        "required: true}", "gate: soft}"
    )


@pytest.mark.parametrize("tier", ["irreversible", "compensable"])
@pytest.mark.parametrize("lost", [False, True])
async def test_a_newer_booking_is_cancelled_too(tier: str, lost: bool) -> None:
    """The same request to cancel, by name, but not the same booking."""

    class Lost(Server):
        async def __call__(self, **kw):
            answer = await super().__call__(**kw)
            if lost and self.sent == ["book", "cancel"]:
                raise ReadError("lost")
            return answer

    server = Lost()
    yaml = _swap(_cancel_by_name(), "tier: irreversible", f"tier: {tier}")
    await _on_server(yaml, server, PAID, "2027-01-06", OFF, PAID, OFF)
    assert server.booked == 0 and server.sent == ["book", "cancel"] * 2


async def test_a_lost_cancellation_tried_again_spares_the_other_booking() -> None:
    class Lost(Server):
        async def __call__(self, **kw):
            answer = await super().__call__(**kw)
            if self.sent[-1] == "cancel":
                raise ReadError("lost")
            return answer

    server = Lost()
    steps = (PAID, "2027-01-06", PAID, OFF, "2027-01-07", OFF)
    await _on_server(_cancel_by_name(), server, *steps)
    assert server.booked == 1 and server.sent == ["book", "book", "cancel"]


@pytest.mark.parametrize("tier", ["irreversible", "compensable"])
async def test_a_booking_that_never_left_is_not_the_one_cancelled(tier: str) -> None:
    class Down(Server):
        async def __call__(self, **kw):
            if "2027-01-06" in str(kw["body"]):
                raise ConnectError("refused")
            return await super().__call__(**kw)

    server = Down()
    yaml = _swap(_cancel_by_id(), "tier: irreversible", f"tier: {tier}")
    await _on_server(yaml, server, PAID, "2027-01-06", PAID, OFF, "2027-01-05", PAID)
    assert server.booked == 1 and server.sent == ["book", "cancel", "book"]


async def test_a_move_tried_again_after_a_timeout_books_once() -> None:
    """It cancels the old booking once more, which is not the one in doubt."""

    class Late(Server):
        """The first booking is made, but the answer to it is lost."""

        async def __call__(self, **kw):
            answer = await super().__call__(**kw)
            if self.sent == ["cancel", "book"] and not self.lost:
                self.lost = True
                raise ReadError("lost")
            return answer

        lost = False

    yaml = _swap(_cancellable(), "/cancel'", "/cancel', body: {id: old}")
    yaml = yaml.replace("required: true}", "gate: soft}")
    steps = "[{tool: create_booking}]"
    yaml = _swap(yaml, steps, "[{tool: cancel}, {tool: create_booking}]")
    server = Late()
    await _on_server(yaml, server, PAID, PAID)
    assert server.lost and server.sent == ["cancel", "book"]


async def test_cancelling_one_booking_leaves_the_other_one_sent() -> None:
    rt, http = _rt(_cancellable(), http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    for date in ("2027-01-05", "2027-01-06"):
        _write(rt, "date", date)
        _hear(rt, "yes, that day")
        await rt.on_external(PAID.model_copy())
    await rt.on_external(OFF)  # the 6th
    _write(rt, "date", "2027-01-05")
    _hear(rt, "and the 5th?")
    await rt.on_external(PAID.model_copy())
    assert http.sent == ["book", "book", "cancel"]
    _write(rt, "date", "2027-01-06")
    _hear(rt, "the 6th after all")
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
    await rt.redirect("b.confirm", "go")  # the "yes" was to the 6th: it stands
    assert http.sent == ["book", "cancel", "book"]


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


async def test_same_booking_waits_for_its_cancellation_under_way() -> None:
    """It used to be taken for the one that was just being cancelled."""

    async def again() -> None:
        tg.start_soon(rt.on_external, PAID.model_copy())
        await anyio.sleep(0.03)

    http = During(cancel=again)
    rt, _ = await _booked_by_webhook(_cancellable(), http)
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_external, OFF)
    assert http.sent == ["book", "cancel", "book"] and len(rt.state.sent) == 1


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
    yaml = _swap(RETRY_YAML, "on_failure: b.unbooked", "on_failure: b.collect")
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
    class Slow(_AllowLLM):
        async def complete(self, messages, **kw):
            await anyio.sleep(0.05)
            return await super().complete(messages, **kw)

    yaml = _swap(YAML, "tools:\n", "tools:\n" + SMS)
    paid = "  - {id: paid, steps: [{tool: create_booking}, {tool: sms}]}\n"
    yaml = _swap(yaml, "pipelines:\n", "pipelines:\n" + paid)
    yaml = _swap(
        yaml, "on: webhook.paid, pipeline: book", "on: webhook.paid, pipeline: paid"
    )
    http = SlowSms()
    rt, _ = _rt(yaml, http=http, intercept_llm=Slow(allow=True))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_external, PAID)
        await anyio.sleep(0.02)
        tg.start_soon(rt.redirect, "b.confirm", "go")  # both ask, one may send
    assert http.sent == ["book"] and rt.state.outcome == "booked"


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


# -- cancelling and booking again --------------------------------------------


class During(Http):
    """Runs a callback once, while the request named by its key is under way."""

    def __init__(self, *answers: int | Exception, **callbacks) -> None:
        super().__init__(*answers)
        self.callbacks = callbacks

    async def __call__(self, **kw):
        answer = await super().__call__(**kw)
        if (callback := self.callbacks.pop(self.sent[-1], None)) is not None:
            await callback()
        return answer


LOOK = "  - {id: look, url: 'https://api.test/look'}\n"
CANCEL_TIERS = [
    "",
    ", tier: reversible",
    ", tier: compensable, requires: [name, date]",
    CANCEL_ONCE,
]


def _step_runs(yaml: str, steps: str, *tools: str) -> str:
    """The booking step has its own pipeline; the webhook only books."""
    yaml = _swap(yaml, "tools:\n", "tools:\n" + "".join(tools))
    own = f"pipelines:\n  - {{id: own, steps: {steps}}}\n"
    yaml = _swap(yaml, "pipelines:\n", own)
    return _swap(yaml, "        pipeline: book\n", "        pipeline: own\n")


REBOOK = "[{tool: cancel}, {tool: create_booking}]"


@pytest.mark.parametrize("tier", CANCEL_TIERS)
async def test_back_at_a_rebooking_step_the_new_booking_is_kept(tier: str) -> None:
    yaml = _step_runs(_cancellable(tier), REBOOK)
    yaml = _swap(yaml, 'when: "pipeline.ok", judge: expr', "when: bye, judge: llm")
    rt, http = await _booked_by_webhook(yaml)
    for _ in range(3):
        await rt.redirect("b.confirm", "book it anew")
        await rt.redirect("b.collect", "a side question")
    assert http.sent == ["book", "cancel", "book"]


async def test_a_yes_to_book_anew_covers_the_new_booking() -> None:
    yaml = _step_runs(_cancellable(CANCEL_ONCE), REBOOK)
    rt, http = _rt(yaml, [_said()], http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    rt.log.append(AgreementEvent(given=False))
    await rt.redirect("b.confirm", "book it anew")
    assert http.sent == ["book"]
    _speak(rt, "Cancel Asha on 5 January and book it again?")
    await rt.on_user_text("yes")
    assert http.sent == ["book", "cancel", "book"] and rt.state.outcome == "booked"


@pytest.mark.parametrize("slow", ["book", "sms"])
async def test_a_cancellation_waits_for_the_run_that_books(slow: str) -> None:
    async def wait() -> None:
        await anyio.sleep(0.05)

    steps = "[{tool: create_booking}, {tool: sms}]"
    http = During(**{slow: wait})
    rt, _ = _rt(_step_runs(_cancellable(), steps, SMS), http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.02)
        tg.start_soon(rt.on_external, OFF)
    assert http.sent == ["book", "sms", "cancel"]
    assert not rt.state.sent  # so that it can be booked again


async def test_a_cancellation_during_the_look_up_waits_as_well() -> None:
    """It freed the booking in the log only: the run still called it booked."""

    async def wait() -> None:
        await anyio.sleep(0.05)

    async def ended() -> None:
        assert rt.state.outcome == "booked"  # the run was over by then

    steps = "[{tool: look}, {tool: create_booking}]"
    http = During(look=wait, cancel=ended)
    rt, _ = await _booked_by_webhook(_step_runs(_cancellable(), steps, LOOK), http)
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.confirm", "go")
        await anyio.sleep(0.02)
        tg.start_soon(rt.on_external, OFF)
    assert http.sent == ["book", "look", "cancel"] and not rt.state.sent


@pytest.mark.parametrize("tier", CANCEL_TIERS)
async def test_a_cancellation_is_about_the_booking_it_was_sent_for(tier: str) -> None:
    async def moves_on() -> None:
        _write(rt, "date", "2027-01-06")

    http = During(cancel=moves_on)
    yaml = _cancellable(tier).replace("required: true}", "gate: soft}")
    rt, _ = await _booked_by_webhook(yaml, http)
    _write(rt, "date", "2027-01-06")
    await rt.on_external(PAID.model_copy())
    _write(rt, "date", "2027-01-05")
    await rt.on_external(OFF)
    assert http.sent == ["book", "book", "cancel"]
    booked = [
        (r.details or {})["date"]
        for r in rt.state.sent.values()
        if r.tool == "create_booking" and r.ok
    ]
    assert booked == ["2027-01-06"]


async def test_a_rewind_keeps_a_cancellation_with_its_booking() -> None:
    rt, http = await _booked_by_webhook(_cancellable(", tier: reversible"))
    _write(rt, "date", "2027-01-06")
    await rt.on_external(PAID.model_copy())
    before = rt.log.version
    _write(rt, "date", "2027-01-05")
    await rt.on_external(OFF)
    assert (await rt.rewind(before, "wrong turn")).status == "done"
    await rt.on_external(PAID.model_copy())
    assert http.sent == ["book", "book", "cancel"]  # the 6th still stands


async def test_another_booking_does_not_repeat_an_earlier_cancellation() -> None:
    yaml = _cancellable(CANCEL_ONCE).replace("required: true}", "gate: soft}")
    rt, http = await _booked_by_webhook(yaml)
    await rt.on_external(OFF)
    _write(rt, "date", "2027-01-06")
    await rt.on_external(PAID.model_copy())
    _write(rt, "date", "2027-01-05")
    await rt.on_external(OFF.model_copy())
    assert http.sent == ["book", "cancel", "book"]
    assert len(rt.state.sent) == 2


@pytest.mark.parametrize("answer", [TimeoutError(), 504])
async def test_compensable_booking_in_doubt_can_be_cancelled_again(answer) -> None:
    yaml = _cancellable(CANCEL_ONCE).replace("required: true}", "gate: soft}")
    yaml = _swap(yaml, "tier: irreversible", "tier: compensable")
    rt, http = await _booked_by_webhook(yaml, Http(200, 200, answer))
    for event in (OFF, PAID, OFF):
        await rt.on_external(event.model_copy())
    assert http.sent == ["book", "cancel", "book", "cancel"]


async def test_goodbye_step_that_cancels_still_saves_the_lead() -> None:
    """An older "no" does not count there, so a cancellation must not renew it."""
    lead = "  - {id: lead, method: POST, url: 'https://api.test/lead', "
    lead += "tier: compensable, requires: [name]}\n"
    bye = "      - {id: bye, on_enter: [cancel, lead], terminal: true, "
    bye += "outcome: cancelled}\n      - id: close\n"
    yaml = _swap(_cancellable(), "tools:\n", "tools:\n" + lead)
    yaml = _swap(yaml, "      - id: close\n", bye)
    yaml += "interrupts:\n  - {id: goodbye, when: says goodbye, to: b.bye}\n"
    rt, http = _rt(yaml, [{**_said(), "interrupt": "goodbye"}], http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    rt.log.append(AgreementEvent(given=False))
    await rt.on_user_text("cancel it, bye")
    assert http.sent == ["book", "cancel", "lead"]
    assert rt.state.outcome == "cancelled"


@pytest.mark.parametrize("logged_after", [False, True])
async def test_older_no_still_counts_after_a_cancellation(logged_after: bool) -> None:
    """It covers the other tools too, and a "yes" to a question asked before the
    cancellation is not to the booking it freed."""
    lead = "  - {id: lead, method: POST, url: 'https://api.test/lead', "
    lead += "tier: compensable, requires: [name]}\n"
    steps = "[{tool: lead}, {tool: create_booking}]"
    rt, http = _rt(_step_runs(_cancellable(), steps, lead), [_said()], http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    rt.log.append(AgreementEvent(given=False))
    await rt.redirect("b.confirm", "go")
    worded = rt.state.version
    if not logged_after:
        _speak(rt, "Asha, 5 January. Shall I go on?")
    await rt.on_external(OFF)
    if logged_after:
        _speak(rt, "Asha, 5 January. Shall I go on?", worded)
    assert awaits_yes(rt._pb, rt._pb.tool("lead"), rt.state)
    await rt.on_user_text("yes")
    assert http.sent == ["book", "cancel"]
    _speak(rt, "Asha, 5 January. Shall I book it again?")
    await rt.on_user_text("yes")
    assert http.sent == ["book", "cancel", "lead", "book"]


# -- a booking already made is not the step's own result ---------------------


async def test_stop_before_a_charge_counts_although_the_booking_was_made() -> None:
    async def stop() -> None:
        rt.log.append(AgreementEvent(given=False))

    charge = SMS.replace("sms", "charge")
    steps = "[{tool: look}, {tool: create_booking}, {tool: charge}]"
    yaml = _step_runs(YAML, steps, LOOK, charge)
    rt, http = await _booked_by_webhook(yaml, During(look=stop))
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["book", "look"] and not rt.state.ended


async def test_stop_after_the_charge_does_not_abandon_a_booking_made() -> None:
    async def stop() -> None:
        rt.log.append(AgreementEvent(given=False))

    charge = SMS.replace("sms", "charge")
    steps = "[{tool: charge}, {tool: look}, {tool: create_booking}]"
    yaml = _step_runs(YAML, steps, LOOK, charge)
    rt, http = await _booked_by_webhook(yaml, During(look=stop))
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["book", "charge", "look"] and rt.state.outcome == "booked"


@pytest.mark.parametrize("by_webhook", [True, False])
async def test_a_detail_cleared_during_the_run_holds_it_back(by_webhook: bool) -> None:
    """It used to raise KeyError once the booking had been sent."""

    async def corrected() -> None:
        _write(rt, "name", "Ravi")

    yaml = _swap(YAML, "required: true}", "required: true, invalidates: [date]}")
    yaml = _swap(yaml, "requires: [name, date]\npipe", "requires: [date, name]\npipe")
    steps = "[{tool: look}, {tool: create_booking}]"
    if by_webhook:
        yaml = _swap(yaml, "[{tool: create_booking}]", steps)
        yaml = _swap(yaml, "tools:\n", "tools:\n" + LOOK)
    else:
        yaml = _step_runs(yaml, steps, LOOK)
    http = During()
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    http.callbacks["look"] = corrected
    if by_webhook:
        await rt.on_external(PAID.model_copy())
    else:
        await rt.redirect("b.confirm", "go")
    assert http.sent.count("book") == 1 and not rt.state.ended


@pytest.mark.parametrize("answer", [200, 504])
@pytest.mark.parametrize("terminal", [False, True])
async def test_step_still_waits_for_its_own_slot(answer: int, terminal: bool) -> None:
    """Its script and rules spoke for a booking that this step never got to."""
    own = "        gate: hard\n        slots: {phone: {type: str, required: true}}\n"
    failed = "          - {when: not pipeline.ok, judge: expr, to: b.collect}\n"
    if terminal:
        rule = '{when: "results.booking.ok", judge: expr, to: b.close}\n'
        yaml = _swap(ON_ENTER_YAML, "        advance_when:\n          - " + rule, "")
        yaml = _swap(yaml, "        gate: hard\n", own + "        terminal: true\n")
    else:
        yaml = _swap(YAML, "        gate: hard\n", own)
        yaml = _swap(yaml, "to: b.close}\n", "to: b.close}\n" + failed)
    rt, http = await _booked_by_webhook(yaml, Http(answer))
    said = await rt.redirect("b.confirm", "go")
    assert http.sent == ["book"] and "Booked for Asha." not in said
    assert rt.state.checkpoint_id == "b.confirm" and not rt.state.ended
    assert "phone" in (rt.state.steering_note or "")


@pytest.mark.parametrize("answer", [200, 500])
async def test_open_step_does_not_announce_a_cancelled_booking(answer: int) -> None:
    rt, _ = await _booking(OPEN_YAML, Http(200, answer))
    assert not script_untrue(rt._pb, rt.state)
    await rt.on_external(OFF)
    assert script_untrue(rt._pb, rt.state)


async def test_unknown_result_names_the_booking_until_it_is_cancelled() -> None:
    rt, _ = await _booked_by_webhook(_cancellable(), Http(TimeoutError()))

    def prompt() -> str:
        return render_view(rt._pb, rt.state).messages[0]["content"]

    _write(rt, "date", "2027-01-06")
    await rt.on_external(PAID.model_copy())
    assert "'create_booking' (name: Asha, date: 2027-01-05)" in prompt()
    assert "date: 2027-01-06)" not in prompt()
    _write(rt, "date", "2027-01-05")
    await rt.on_external(OFF)
    assert "Result unknown" not in prompt()


async def test_entered_again_during_the_look_up_does_not_hang() -> None:
    """Each entry waited for the booking the other one had still to make."""

    class SlowLook(Http):
        async def __call__(self, **kw):
            answer = await super().__call__(**kw)
            if self.sent[-1] == "look":
                await anyio.sleep(0.05)
            return answer

    yaml = _cancellable().replace("pipeline: book\n", "on_enter: [ID]\n", 1)
    yaml = yaml.replace("[ID]", "[look, cancel, create_booking]")
    yaml = _swap(yaml, 'when: "pipeline.ok", judge: expr', "when: bye, judge: llm")
    yaml = _swap(yaml, "tools:\n", "tools:\n" + LOOK)
    rt, http = _rt(yaml, http=SlowLook())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    with anyio.fail_after(2):
        async with anyio.create_task_group() as tg:
            tg.start_soon(rt.redirect, "b.confirm", "go")
            await anyio.sleep(0.02)
            await rt.redirect("b.collect", "wait")
            tg.start_soon(rt.redirect, "b.confirm", "go")
    assert http.sent.count("book") == 1 and http.sent[-1] == "book"


@pytest.mark.parametrize("older_no", [True, False])
async def test_goodbye_step_does_not_book_again_unasked(older_no: bool) -> None:
    bye = "      - {id: bye, on_enter: [cancel, create_booking], terminal: true, "
    bye += "on_failure: b.unbooked}\n"
    yaml = _swap(_cancellable(), "      - id: close\n", bye + "      - id: close\n")
    yaml += "interrupts:\n  - {id: goodbye, when: says goodbye, to: b.bye}\n"
    rt, http = _rt(yaml, [{**_said(), "interrupt": "goodbye"}], http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    if older_no:
        rt.log.append(AgreementEvent(given=False))
    await rt.on_user_text("bye")
    assert http.sent == ["book", "cancel"]


@pytest.mark.parametrize("other", ["[create_booking]", "[look, create_booking]"])
async def test_a_step_left_during_its_look_up_does_not_block_the_next(other) -> None:
    yaml = _swap(_cancellable(), "tools:\n", "tools:\n" + LOOK)
    steps = "      - {id: move, on_enter: [look, cancel, create_booking]"
    steps += ", on_failure: b.unbooked}\n"
    steps += f"      - {{id: again, on_enter: {other}, on_failure: b.unbooked}}\n      - id: close\n"
    yaml = _swap(yaml, "      - id: close\n", steps)

    async def wait() -> None:
        await anyio.sleep(0.05)

    rt, http = _rt(yaml, http=During(look=wait))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    with anyio.fail_after(2):
        async with anyio.create_task_group() as tg:
            tg.start_soon(rt.redirect, "b.move", "go")
            await anyio.sleep(0.02)
            tg.start_soon(rt.redirect, "b.again", "go")
    assert http.sent.count("book") == 1 and len(rt.state.sent) == 1


async def test_new_booking_can_be_cancelled_for_the_same_reason() -> None:
    """The reason changed in between: the first cancellation was not forgotten."""
    yaml = _cancellable(", tier: irreversible, requires: [name, date, reason]")
    yaml = _swap(
        yaml, "slots:\n", "slots:\n          reason: {type: str, gate: soft}\n"
    )
    yaml = yaml.replace("required: true}", "gate: soft}")
    rt, http = _rt(yaml, http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    _write(rt, "reason", "ill")
    await rt.on_external(PAID)
    await rt.on_external(OFF)
    _write(rt, "reason", "none")
    await rt.on_external(PAID.model_copy())
    _write(rt, "reason", "ill")
    await rt.on_external(OFF.model_copy())
    assert http.sent == ["book", "cancel", "book", "cancel"]


async def test_compensable_booking_changed_while_sent_can_be_cancelled() -> None:
    async def moves_on() -> None:
        _write(rt, "date", "2027-01-06")

    yaml = _cancellable(CANCEL_ONCE).replace("required: true}", "gate: soft}")
    yaml = _swap(yaml, "tier: irreversible", "tier: compensable")
    http = During()
    rt, _ = await _booked_by_webhook(yaml, http)
    await rt.on_external(OFF)
    http.callbacks["book"] = moves_on
    await rt.on_external(PAID.model_copy())
    _write(rt, "date", "2027-01-05")
    await rt.on_external(OFF.model_copy())
    assert http.sent == ["book", "cancel", "book", "cancel"]


async def test_cancellation_delivered_twice_leaves_the_other_booking() -> None:
    async def twice() -> None:
        tg.start_soon(rt.on_external, OFF.model_copy())
        await anyio.sleep(0.03)

    http = During()
    rt, _ = await _booked_by_webhook(_cancellable(", timeout: 5"), http)
    _write(rt, "date", "2027-01-06")
    await rt.on_external(PAID.model_copy())
    _write(rt, "date", "2027-01-05")
    http.callbacks["cancel"] = twice
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_external, OFF)
    booked = [(r.details or {})["date"] for r in rt.state.sent.values()]
    assert http.sent == ["book", "book", "cancel", "cancel"]
    assert booked == ["2027-01-06"]


@pytest.mark.parametrize("tier", CANCEL_TIERS)
async def test_step_that_booked_anew_speaks_its_script(tier: str) -> None:
    yaml = _step_runs(_cancellable(tier), REBOOK)
    rt, http = await _booked_by_webhook(yaml)
    said = await rt.redirect("b.confirm", "book it anew")
    assert http.sent == ["book", "cancel", "book"] and "Booked for Asha." in said


async def test_later_tool_may_rewrite_a_detail_of_the_booking() -> None:
    ticket = "  - {id: ticket, method: POST, url: 'https://api.test/ticket', "
    ticket += "slot_updates: {name: id}}\n"
    yaml = _step_runs(YAML, "[{tool: create_booking}, {tool: ticket}]", ticket)
    rt, http = _rt(yaml, http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    said = await rt.redirect("b.confirm", "go")
    assert http.sent == ["book", "ticket"] and "Booked for b2." in said


async def test_no_go_ahead_is_needed_for_a_booking_already_made() -> None:
    rt, http = await _booked_by_webhook(YAML)
    rt._intercept_llm = _AllowLLM(allow=False)
    said = await rt.redirect("b.confirm", "go")
    assert http.sent == ["book"] and "Booked for Asha." in said


async def test_booking_waits_for_every_cancellation_under_way() -> None:
    """A webhook's one went unnoticed while a step was cancelling too. Its answer
    then wiped the new booking from what was sent."""

    class SlowCancels(Http):
        async def __call__(self, **kw):
            answer = await super().__call__(**kw)
            if self.sent[-1] == "cancel":
                await anyio.sleep(0.03 * self.sent.count("cancel"))
            return answer

    undo = "      - {id: undo, pipeline: undo}\n      - id: close\n"
    yaml = _swap(_cancellable(), "      - id: close\n", undo)
    rt, http = await _booked_by_webhook(yaml, SlowCancels())
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.undo", "cancel it")
        await anyio.sleep(0.01)
        tg.start_soon(rt.on_external, OFF)
        await anyio.sleep(0.01)
        tg.start_soon(rt.on_external, PAID.model_copy())
    assert http.sent == ["book", "cancel", "cancel", "book"]
    assert len(rt.state.sent) == 1


def _stays_open(yaml: str) -> str:
    return _swap(yaml, 'when: "pipeline.ok", judge: expr', "when: bye, judge: llm")


async def test_script_is_not_repeated_for_a_date_that_was_not_booked() -> None:
    rt, http = _rt(_stays_open(_cancellable()), http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert not script_untrue(rt._pb, rt.state)
    _write(rt, "date", "2027-01-06")  # the caller's wish, only the 5th is booked
    assert script_untrue(rt._pb, rt.state)
    await rt.on_external(OFF)
    assert http.sent == ["book", "cancel"] and script_untrue(rt._pb, rt.state)


async def test_script_is_untrue_when_a_rewritten_booking_is_cancelled() -> None:
    ticket = "  - {id: ticket, method: POST, url: 'https://api.test/ticket', "
    ticket += "slot_updates: {name: id}}\n"
    steps = "[{tool: create_booking}, {tool: ticket}]"
    yaml = _stays_open(_step_runs(_cancellable(), steps, ticket))
    rt, http = _rt(yaml, http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert not script_untrue(rt._pb, rt.state)
    await rt.on_external(OFF)
    assert http.sent == ["book", "ticket", "cancel"] and not rt.state.sent
    assert script_untrue(rt._pb, rt.state)


async def test_script_is_spoken_when_another_booking_was_cancelled() -> None:
    rt, http = await _booked_by_webhook(_cancellable())
    _write(rt, "date", "2027-01-06")
    await rt.on_external(PAID.model_copy())
    _write(rt, "date", "2027-01-05")
    await rt.on_external(OFF)
    _write(rt, "date", "2027-01-06")  # still stands, and is reused
    said = await rt.redirect("b.confirm", "go")
    assert http.sent == ["book", "book", "cancel"] and "Booked for Asha." in said


async def test_script_of_a_cancelling_step_that_skips_the_rebooking() -> None:
    requires = "    requires: [name, date]\n"
    yaml = _swap(_cancellable(), requires, requires + "    when: slots.again\n")
    yaml = _swap(
        yaml, "slots:\n", "slots:\n          again: {type: bool, gate: soft}\n"
    )
    undo = "      - {id: undo, on_enter: [cancel, create_booking], "
    undo += "on_failure: b.unbooked, "
    undo += "say_verbatim: 'It is cancelled.'}\n      - id: close\n"
    yaml = _swap(yaml, "      - id: close\n", undo)
    rt, http = _rt(yaml, http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    _write(rt, "again", True)
    await rt.on_external(PAID)
    _write(rt, "again", False)
    await rt.redirect("b.undo", "cancel it")
    assert http.sent == ["book", "cancel"] and not script_untrue(rt._pb, rt.state)


async def test_a_step_left_still_cancels_after_the_webhook_that_books() -> None:
    """Sent before that booking was logged, the cancellation was lost on it."""

    async def wait() -> None:
        await anyio.sleep(0.04)

    async def slow() -> None:
        await anyio.sleep(0.12)

    sms = "  - {id: sms, method: POST, url: 'https://api.test/sms'}\n"
    yaml = _swap(_cancellable(), "tools:\n", "tools:\n" + LOOK + sms)
    move = "      - {id: move, on_enter: [look, cancel, create_booking], "
    move += "on_failure: b.unbooked}\n"
    yaml = _swap(yaml, "      - id: close\n", move + "      - id: close\n")
    booking = "{id: book, steps: [{tool: create_booking}"
    yaml = _swap(yaml, booking, booking + ", {tool: sms}")
    rt, http = _rt(yaml, http=During(look=wait, sms=slow))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    with anyio.fail_after(3):
        async with anyio.create_task_group() as tg:
            tg.start_soon(rt.on_external, PAID)
            await anyio.sleep(0.02)
            tg.start_soon(rt.redirect, "b.move", "move it")
            await anyio.sleep(0.01)
            tg.start_soon(rt.redirect, "b.collect", "wait")
    assert http.sent == ["book", "sms", "look", "cancel"] and not rt.state.sent


# -- the script goes by what this visit sent --------------------------------


def _tool(tool_id: str, more: str = "") -> str:
    url = f"https://api.test/{tool_id}"
    return f"  - {{id: {tool_id}, method: POST, url: '{url}'{more}}}\n"


def _untrue(rt) -> bool:
    return script_untrue(rt._pb, rt.state)


_COMPENSATED = "tier: irreversible\n    compensate: cancel"
CRM = _tool("crm", ", slot_updates: {name: id}")
_BYE = "when: bye, judge: llm"
_THEN_MAIL = "[{tool: create_booking}, {tool: mail}]"
_BOOK_THEN_MAIL = "on_enter: [create_booking]\n        pipeline: mail\n"
THEN_CRM = "[{tool: create_booking}, {tool: crm}]"


async def test_a_tools_own_detail_does_not_hide_what_the_caller_changed() -> None:
    rt, _ = await _booking(_stays_open(_step_runs(YAML, THEN_CRM, CRM)))
    assert not _untrue(rt)  # the name was rewritten: still that booking
    _write(rt, "name", "B2")  # and the caller takes it up
    assert not _untrue(rt)
    _write(rt, "date", "2027-01-06")
    assert _untrue(rt)
    _write(rt, "date", "2027-01-05")
    assert not _untrue(rt)


async def test_a_detail_rewritten_before_the_booking_is_not_the_callers_change() -> (
    None
):
    steps = "[{tool: crm}, {tool: create_booking}]"
    rt, _ = await _booking(_stays_open(_step_runs(YAML, steps, CRM)))
    assert not _untrue(rt)
    _write(rt, "date", "2027-01-06")
    assert _untrue(rt)
    _write(rt, "date", "2027-01-05")
    assert not _untrue(rt)


async def test_a_detail_cleared_before_the_booking_is_not_the_callers_change() -> None:
    times = _tool("times", ", slot_updates: {free: id}")
    steps = "[{tool: times}, {tool: create_booking}]"
    free = "free: {type: str, gate: soft, invalidates: [date]}"
    yaml = _swap(YAML, "slots:\n", f"slots:\n          {free}\n")
    rt, http = await _booking(_stays_open(_step_runs(yaml, steps, times)))
    assert http.sent == ["times", "book"] and "date" not in rt.state.slots
    assert not _untrue(rt)


async def test_a_run_cut_off_after_the_booking_does_not_hide_a_new_date() -> None:
    async def new_date() -> None:
        _write(rt, "date", "2027-01-07")
        await anyio.sleep_forever()

    yaml = _swap(ON_ENTER_YAML, 'when: "results.booking.ok", judge: expr', _BYE)
    yaml = _swap(yaml, "tools:\n", "tools:\n" + _tool("mail"))
    yaml = _swap(yaml, "[{tool: create_booking}]", _THEN_MAIL)
    http = During(mail=new_date)
    rt, _ = await _booking(yaml, http)
    _write(rt, "date", "2027-01-06")
    with anyio.move_on_after(0.05):
        await rt.on_external(PAID)
    assert http.sent == ["book", "book", "mail"] and _untrue(rt)


async def test_a_run_cut_off_after_the_booking_does_not_hide_a_cleared_date() -> None:
    async def other_service() -> None:
        _write(rt, "service", "massage")
        await anyio.sleep_forever()

    service = "service: {type: str, gate: soft, invalidates: [date]}"
    yaml = _swap(ON_ENTER_YAML, 'when: "results.booking.ok", judge: expr', _BYE)
    yaml = _swap(yaml, "slots:\n", f"slots:\n          {service}\n")
    yaml = _swap(yaml, "tools:\n", "tools:\n" + _tool("mail"))
    yaml = _swap(yaml, "[{tool: create_booking}]", _THEN_MAIL)
    rt, http = await _booking(yaml, During(mail=other_service))
    _write(rt, "date", "2027-01-06")
    with anyio.move_on_after(0.05):
        await rt.on_external(PAID)
    assert http.sent == ["book", "book", "mail"] and "date" not in rt.state.slots
    assert _untrue(rt)


async def test_booking_cancelled_while_another_pipeline_runs() -> None:
    yaml = _swap(_cancellable(), "pipeline: book\n", _BOOK_THEN_MAIL)
    yaml = _swap(yaml, "tools:\n", "tools:\n" + _tool("mail"))
    mail = "pipelines:\n  - {id: mail, steps: [{tool: mail}]}\n"
    yaml = _swap(_stays_open(yaml), "pipelines:\n", mail)
    http = During(mail=lambda: rt.on_external(OFF))
    rt, _ = _rt(yaml, http=http)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["book", "mail", "cancel"] and _untrue(rt)


async def test_a_new_date_during_a_move_that_reuses_the_booking() -> None:
    async def new_date() -> None:
        _write(rt, "date", "2027-01-06")

    steps = "[{tool: create_booking}, {tool: cancel}]"
    yaml = _stays_open(_step_runs(_cancellable(), steps))
    rt, http = _rt(yaml, http=During())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.on_external(PAID)
    http.callbacks["cancel"] = new_date
    await rt.redirect("b.confirm", "go")
    assert _untrue(rt)


async def test_a_looked_up_detail_does_not_hide_what_the_caller_changed() -> None:
    look = _tool("look", ", tier: reversible, slot_updates: {doctor: id}")
    yaml = _swap(ON_ENTER_YAML, "tools:\n", "tools:\n" + look)
    yaml = _swap(yaml, "[create_booking]", "[look, create_booking]")
    needs = "    requires: [name, date"
    yaml = _swap(yaml, needs, needs + ", doctor")
    yaml = _swap(yaml, 'when: "results.booking.ok", judge: expr', "when: a, judge: llm")
    rt, http = await _booking(yaml)
    assert http.sent == ["look", "book"] and not _untrue(rt)
    _write(rt, "date", "2027-01-06")
    assert _untrue(rt)


@pytest.mark.parametrize("cancelled, again", [(200, 409), (504, 200)])
async def test_script_after_a_cancellation_and_a_failed_rebooking(
    cancelled: int, again: int
) -> None:
    rt, http = await _booking(_stays_open(_cancellable()), Http(200, cancelled, again))
    await rt.on_external(OFF)
    assert _untrue(rt)
    await rt.on_external(PAID)
    assert http.sent == ["book", "cancel", "book"][: 3 if again == 409 else 2]
    assert _untrue(rt)


async def test_moved_booking_is_announced_when_the_old_one_is_cancelled_last() -> None:
    steps = "[{tool: create_booking}, {tool: cancel}]"
    rt, http = await _booking(_stays_open(_step_runs(_cancellable(), steps)))
    assert http.sent == ["book", "cancel"] and not _untrue(rt)
    _write(rt, "date", "2027-01-06")
    assert _untrue(rt)


@pytest.mark.parametrize("tier", CANCEL_TIERS)
@pytest.mark.parametrize("answer", [200, 409, 504])
async def test_moved_booking_that_is_cancelled_too(tier: str, answer: int) -> None:
    steps = "[{tool: create_booking}, {tool: cancel}]"
    yaml = _stays_open(_step_runs(_cancellable(tier), steps))
    rt, http = await _booking(yaml, Http(200, 200, answer))
    again = OFF.model_copy()
    await rt.on_external(again)
    sent_anew = http.sent == ["book", "cancel", "cancel"]
    assert _untrue(rt) is (sent_anew and answer != 409)


async def test_script_stands_when_the_caller_goes_back_to_an_earlier_booking() -> None:
    rt, http = await _booked_by_webhook(_stays_open(YAML))
    _write(rt, "date", "2027-01-06")
    await rt.redirect("b.confirm", "go")
    _write(rt, "date", "2027-01-05")
    assert http.sent == ["book", "book"] and not _untrue(rt)


@pytest.mark.parametrize("tier", CANCEL_TIERS)
async def test_script_of_a_step_that_cancels_and_books_on_entry(tier: str) -> None:
    yaml = _swap(ON_ENTER_YAML, "tier: irreversible", _COMPENSATED)
    yaml = _swap(yaml, "tools:\n", "tools:\n" + _tool("cancel", tier))
    yaml = _swap(yaml, "[create_booking]", "[cancel, create_booking]")
    rt, http = _rt(yaml, http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    said = await rt.redirect("b.confirm", "go")
    assert http.sent == ["cancel", "book"] and "Booked for Asha." in said


async def test_tool_that_clears_a_detail_does_not_hide_the_booking() -> None:
    times = _tool("times", ", slot_updates: {free: id}")
    steps = "[{tool: create_booking}, {tool: times}]"
    yaml = _stays_open(_step_runs(YAML, steps, times))
    free = "slots:\n          free: {type: str, gate: soft, invalidates: [date]}\n"
    rt, _ = await _booking(_swap(yaml, "slots:\n", free))
    assert "date" not in rt.state.slots and not _untrue(rt)


async def test_caller_who_clears_a_detail_has_not_booked_that() -> None:
    who = "name: {type: str, required: true"
    yaml = _swap(YAML, who, who + ", invalidates: [date]")
    rt, _ = _rt(_stays_open(yaml), http=Http())
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "go")
    assert not _untrue(rt)
    _write(rt, "name", "Ravi")
    _write(rt, "name", "Asha")
    assert "date" not in rt.state.slots and _untrue(rt)


async def test_an_earlier_booking_does_not_stand_in_for_a_cancelled_one() -> None:
    yaml = _stays_open(_step_runs(_cancellable(), THEN_CRM, CRM))
    rt, http = await _booked_by_webhook(yaml)
    _write(rt, "name", "Ravi")
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["book", "book", "crm"] and not _untrue(rt)
    await rt.on_external(OFF)
    assert len(rt.state.sent) == 1 and _untrue(rt)


async def test_cancellation_stands_when_the_caller_names_a_new_day() -> None:
    yaml = _cancellable(", tier: irreversible, requires: [name, date]")
    undo = "      - {id: undo, on_enter: [cancel], say_verbatim: 'Cancelled.', "
    undo += "on_failure: b.unbooked}\n"
    yaml = _swap(yaml, "      - id: close\n", undo + "      - id: close\n")
    rt, http = await _booked_by_webhook(yaml)
    await rt.redirect("b.undo", "cancel it")
    _write(rt, "date", "2027-01-06")
    assert http.sent == ["book", "cancel"] and not _untrue(rt)


async def test_reused_booking_is_not_announced_for_a_date_changed_meanwhile() -> None:
    async def moves_on() -> None:
        _write(rt, "date", "2027-01-06")

    steps = "[{tool: create_booking}, {tool: sms}]"
    http = During()
    yaml = _stays_open(_step_runs(YAML, steps, _tool("sms")))
    rt, _ = await _booked_by_webhook(yaml, http)
    http.callbacks["sms"] = moves_on
    await rt.redirect("b.confirm", "go")
    assert http.sent == ["book", "sms"] and _untrue(rt)


@pytest.mark.parametrize("on_enter", [False, True])
async def test_the_next_booking_waits_for_a_cancellation_to_come(on_enter) -> None:
    """The last wish counts, and the cancellation is about the older booking."""

    async def wait() -> None:
        await anyio.sleep(0.03)

    async def slow() -> None:
        await anyio.sleep(0.08)

    refund = _tool("refund", ", tier: irreversible, requires: [name]")
    yaml = _swap(_cancellable(), "tools:\n", "tools:\n" + LOOK + refund)
    if on_enter:
        yaml = _swap(yaml, "pipeline: book\n", "on_enter: [create_booking]\n")
        yaml = _swap(yaml, '"pipeline.ok"', '"results.booking.ok"')
    move = "      - {id: move, on_enter: [look, cancel, refund], "
    move += "on_failure: b.unbooked}\n"
    yaml = _swap(yaml, "      - id: close\n", move + "      - id: close\n")
    rt, http = _rt(yaml, http=During(look=wait, book=slow))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    logged = []
    http.callbacks["cancel"] = lambda: _note(logged, rt)
    with anyio.fail_after(3):
        async with anyio.create_task_group() as tg:
            tg.start_soon(rt.redirect, "b.move", "cancel and refund")
            await anyio.sleep(0.01)
            tg.start_soon(rt.redirect, "b.confirm", "book it after all")
    assert http.sent == ["look", "cancel", "book"]
    assert logged == [0] and len(rt.state.sent) == 1


async def test_two_steps_with_a_look_up_do_not_wait_for_each_other() -> None:
    async def wait() -> None:
        await anyio.sleep(0.03)

    yaml = _swap(_cancellable(), "tools:\n", "tools:\n" + LOOK)
    steps = "      - {id: move, on_enter: [look, cancel]}\n"
    steps += "      - {id: again, on_enter: [look, create_booking], "
    steps += "on_failure: b.unbooked}\n"
    yaml = _swap(yaml, "      - id: close\n", steps + "      - id: close\n")
    rt, http = _rt(yaml, http=During(look=wait))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    with anyio.fail_after(3):
        async with anyio.create_task_group() as tg:
            tg.start_soon(rt.redirect, "b.move", "cancel it")
            await anyio.sleep(0.01)
            http.callbacks["look"] = slow = lambda: anyio.sleep(0.06)
            tg.start_soon(rt.redirect, "b.again", "book it after all")
    assert slow and http.sent == ["look", "look", "cancel", "book"]
    assert len(rt.state.sent) == 1


@pytest.mark.parametrize("refund", [False, True])
@pytest.mark.parametrize("book_takes", [0, 0.08])
@pytest.mark.parametrize("date", ["2027-01-05", "2027-01-06"])
async def test_moved_booking_is_not_the_one_cancelled(refund, book_takes, date) -> None:
    """The cancel body is filled in late: it must not name the new booking."""

    class Desk(Http):
        live: dict[str, str] = {}

        async def __call__(self, *, url, body, **kw):
            _, answer = await super().__call__(url=url, body=body, **kw)
            await anyio.sleep({"look": 0.03, "book": book_takes}.get(self.sent[-1], 0))
            if self.sent[-1] == "book":
                self.live[answer["id"]] = body["date"]
            if "id" in (body or {}):
                self.live.pop(body["id"], None)
            return 200, answer

    tools = LOOK + _tool("refund", ", tier: irreversible, requires: [name]")
    yaml = _cancellable(", body: {id: '{{ results.booking.data.id }}'}")
    yaml = _swap(_stays_open(yaml), "tools:\n", "tools:\n" + tools)
    entry = "[look, cancel, refund]" if refund else "[look, cancel]"
    move = f"      - {{id: move, goal: g, on_enter: {entry}, "
    move += "on_failure: b.unbooked}\n"
    yaml = _swap(yaml, "      - id: close\n", move + "      - id: close\n")
    http = Desk()
    http.live = {}
    rt, _ = await _booking(yaml, http)
    with anyio.fail_after(3):
        async with anyio.create_task_group() as tg:
            tg.start_soon(rt.redirect, "b.move", "cancel it")
            await anyio.sleep(0.01)
            _write(rt, "date", date)
            tg.start_soon(rt.redirect, "b.confirm", "no, book this one")
    if date == "2027-01-05":  # asks before the same booking is made again
        assert "book" not in http.sent[1:] and _untrue(rt)
    else:
        assert list(http.live.values()) == [date]


async def test_a_rewind_wakes_the_step_that_waits() -> None:
    async def wait() -> None:
        await anyio.sleep(0.05)

    yaml = _swap(_cancellable(), "pipeline: book\n", "on_enter: [create_booking]\n")
    yaml = _swap(_stays_open(yaml), "tools:\n", "tools:\n" + LOOK)
    move = "      - {id: move, goal: g, on_enter: [look, cancel]}\n"
    yaml = _swap(yaml, "      - id: close\n", move + "      - id: close\n")
    rt, http = _rt(yaml, http=During(look=wait))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    with anyio.fail_after(3):
        async with anyio.create_task_group() as tg:
            tg.start_soon(rt.redirect, "b.move", "cancel it")
            await anyio.sleep(0.01)
            version = rt.log.version
            tg.start_soon(rt.redirect, "b.confirm", "book it after all")
            await anyio.sleep(0.01)
            tg.start_soon(partial(rt.rewind, version, "undo", confirmed=True))
    assert http.sent == ["look", "cancel"] and not rt._in_flight


async def test_a_line_during_the_look_up_does_not_wait_for_the_cancellation() -> None:
    yaml = _swap(_cancellable(), "tools:\n", "tools:\n" + LOOK)
    move = "      - {id: move, goal: g, on_enter: [look, cancel]}\n"
    yaml = _swap(yaml, "      - id: close\n", move + "      - id: close\n")
    rt, http = await _booking(_stays_open(yaml), During(look=lambda: anyio.sleep(0.2)))
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.move", "cancel it")
        await anyio.sleep(0.01)
        await rt.on_user_text("hello?")
        assert http.sent == ["book", "look"]
    assert http.sent == ["book", "look", "cancel"]


NOTE = ExternalEvent(kind="webhook", name="note", payload={})


def _cancelling_step(step: str, pipelines: str = "", *tools: str) -> str:
    """The booked call can go on to ``step``; an unrelated webhook looks up."""
    yaml = _swap(_stays_open(_cancellable()), "tools:\n", "tools:\n" + "".join(tools))
    yaml = _swap(yaml, "tools:\n", "tools:\n" + LOOK)
    look = "  - {id: look, steps: [{tool: look}]}\n"
    yaml = _swap(yaml, "pipelines:\n", "pipelines:\n" + look + pipelines)
    on_note = "  - {id: note, on: webhook.note, pipeline: look}\n"
    yaml = _swap(yaml, "handlers:\n", "handlers:\n" + on_note)
    move = f"      - {{id: move, goal: g, on_failure: b.unbooked, {step}}}\n"
    return _swap(yaml, "      - id: close\n", move + "      - id: close\n")


async def _interrupted(rt, webhook: bool) -> None:
    """Something harmless happens while the step ``move`` is being entered."""
    with anyio.fail_after(3):
        async with anyio.create_task_group() as tg:
            tg.start_soon(rt.redirect, "b.move", "cancel it")
            await anyio.sleep(0.01)
            if webhook:
                await rt.on_external(NOTE)
            else:
                await rt.on_user_text("okay")
    assert not rt._in_flight and not rt._reserved


@pytest.mark.parametrize("webhook", [False, True])
async def test_a_pipeline_that_cancels_is_not_started_twice(webhook: bool) -> None:
    yaml = _cancelling_step("pipeline: undo")
    slow = During(cancel=lambda: anyio.sleep(0.05))
    rt, http = await _booking(yaml, slow)
    await _interrupted(rt, webhook)
    assert http.sent.count("cancel") == 1


@pytest.mark.parametrize("webhook", [False, True])
@pytest.mark.parametrize("entry", ["[cancel]", "[look, cancel]"])
async def test_a_refund_waits_for_the_answer_to_the_cancellation(
    entry: str, webhook: bool
) -> None:
    refund = _tool("refund", ", tier: irreversible, requires: [name]")
    pay_back = "  - {id: pay_back, steps: [{tool: refund}]}\n"
    step = f"on_enter: {entry}, pipeline: pay_back"
    answered: list[bool] = []

    async def refunded() -> None:
        answered.append("cancel" in rt.state.tools_called)

    async def slow() -> None:
        await anyio.sleep(0.05)

    http = During(look=slow, cancel=slow, refund=refunded)
    rt, _ = await _booking(_cancelling_step(step, pay_back, refund), http)
    await _interrupted(rt, webhook)
    assert answered == [True] and http.sent.count("cancel") == 1


@pytest.mark.parametrize("by_webhook", [False, True])
@pytest.mark.parametrize("tier", ["", ", run_once: true", ", tier: compensable"])
async def test_a_refund_waits_while_the_cancellation_waits_for_the_booking(
    tier: str, by_webhook: bool
) -> None:
    refund = _tool("refund", ", tier: irreversible, requires: [name]")
    pay_back = "  - {id: pay_back, steps: [{tool: refund}]}\n"
    step = "on_enter: [cancel], pipeline: pay_back"
    yaml = _cancelling_step(step, pay_back, refund)
    yaml = _swap(yaml, "https://api.test/cancel'", f"https://api.test/cancel'{tier}")
    slow = During(book=lambda: anyio.sleep(0.05), cancel=lambda: anyio.sleep(0.02))
    rt, http = _rt(yaml, http=slow)
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    with anyio.fail_after(3):
        async with anyio.create_task_group() as tg:
            if by_webhook:
                tg.start_soon(rt.on_external, PAID)
            else:
                tg.start_soon(rt.redirect, "b.confirm", "go")
            await anyio.sleep(0.01)
            tg.start_soon(rt.redirect, "b.move", "cancel it")
            await anyio.sleep(0.01)
            tg.start_soon(rt.on_user_text, "yes")
    assert http.sent == ["book", "cancel", "refund"] and not rt._in_flight


@pytest.mark.parametrize("tier", ["", ", tier: compensable"])
@pytest.mark.parametrize("busy", [False, True])
async def test_only_a_step_with_more_to_do_waits_after_its_cancellation(
    busy: bool, tier: str
) -> None:
    """A refund may need what the slow tool finds; a note keeps nobody waiting."""
    pay_back = "  - {id: pay_back, steps: [{tool: refund}]}\n"
    step = "on_enter: [cancel, crm]" + (", pipeline: pay_back" if busy else "")
    tools = [_tool("crm"), _tool("refund", ", tier: compensable")]
    slow = During(crm=lambda: anyio.sleep(0.05))
    yaml = _cancelling_step(step, pay_back, *tools)
    yaml = _swap(yaml, "https://api.test/cancel'", f"https://api.test/cancel'{tier}")
    rt, http = await _booking(yaml, slow)
    landed: list[bool] = []
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.move", "cancel it")
        await anyio.sleep(0.01)
        await rt.on_user_text("okay")
        landed.append("crm" in rt.state.tools_called)
    assert landed == [busy]
    assert http.sent == ["book", "cancel", "crm", *(["refund"] if busy else [])]


async def test_moving_a_booking_away_and_back_as_the_guide_says() -> None:
    class Desk(Http):
        live: dict[str, str] = {}

        async def __call__(self, *, url, body, **kw):
            _, answer = await super().__call__(url=url, body=body, **kw)
            if self.sent[-1] == "book":
                if body["date"] == "2027-01-07":
                    return 409, {}  # taken: the old booking is gone by now
                self.live[answer["id"]] = body["date"]
                _write(rt, "old_id", answer["id"])  # as the look-up would find it
            elif self.live.pop(body["id"], None) is None:
                return 404, {}
            return 200, answer

    steps = "[{tool: cancel, on: {http_404: continue}}, {tool: create_booking}]"
    old = ", when: slots.old_id, body: {id: '{{ slots.old_id }}'}"
    yaml = _stays_open(_step_runs(_cancellable(old), steps))
    yaml = _swap(
        yaml, "slots:\n", "slots:\n          old_id: {type: str, gate: soft}\n"
    )
    yaml = _swap(yaml, "id: unbooked\n        terminal: true\n", "id: unbooked\n")
    rt, http = _rt(yaml, http=Desk())
    http.live = {}
    await rt.start()
    _write(rt, "name", "Asha")
    for day in (5, 6, 5, 7, 8):
        date = f"2027-01-0{day}"
        _write(rt, "date", date)
        rt.log.append(AgreementEvent(given=True, tools=["create_booking"]))
        await rt.redirect("b.confirm", "go")
        assert list(http.live.values()) == ([] if date == "2027-01-07" else [date])


async def test_a_goodbye_does_not_drop_a_booking_that_waits() -> None:
    yaml = _cancelling_step("on_enter: [cancel]")
    last = "      - {id: last, on_enter: [create_booking], terminal: true, "
    last += "on_failure: b.unbooked}\n"
    yaml = _swap(yaml, "      - id: close\n", last + "      - id: close\n")
    yaml += "interrupts: [{id: goodbye, when: 'says goodbye', to: b.last}]\n"
    rt, http = await _booking(yaml, During(cancel=lambda: anyio.sleep(0.05)))
    with anyio.fail_after(3):
        async with anyio.create_task_group() as tg:
            tg.start_soon(rt.redirect, "b.move", "cancel it")
            await anyio.sleep(0.01)
            _write(rt, "date", "2027-01-06")
            tg.start_soon(rt.redirect, "b.last", "no, the 6th, and bye")
            await anyio.sleep(0.01)
            goodbye = AdvanceEvent(
                from_checkpoint="b.last",
                to_checkpoint="b.last",
                rule="interrupt:goodbye",
                by="director",
            )
            tg.start_soon(rt._apply_with_entry, [goodbye], [])
    assert http.sent == ["book", "cancel", "book"] and rt.state.ended


@pytest.mark.parametrize("skipped", [False, True])
async def test_a_new_booking_does_not_wait_for_what_follows_the_cancellation(
    skipped: bool,
) -> None:
    yaml = _cancelling_step("on_enter: [look, cancel, crm]", "", _tool("crm"))
    if skipped:
        yaml = _swap(yaml, "{id: cancel, ", "{id: cancel, when: 'not slots.date', ")
    slow = During(look=lambda: anyio.sleep(0.05), crm=lambda: anyio.sleep(0.3))
    rt, http = await _booking(yaml, slow)
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.redirect, "b.move", "cancel it")
        await anyio.sleep(0.01)
        _write(rt, "date", "2027-01-06")
        with anyio.fail_after(0.2):
            await rt.redirect("b.confirm", "no, the 6th")
    cancelled = [] if skipped else ["cancel"]
    assert http.sent == ["book", "look", *cancelled, "crm", "book"]


async def _note(logged: list[int], rt) -> None:
    logged.append(len(rt.state.sent))


# -- other tools, older logs, and what the loader says ----------------------


@pytest.mark.parametrize("requires", [False, True])
async def test_continue_after_no_answer_only_without_requires(requires: bool) -> None:
    tier = ", tier: irreversible, requires: [name]"
    sms = tier if requires else ", tier: compensable"
    steps = "[{tool: sms, on: {failed: continue}}, {tool: create_booking}]"
    yaml = _step_runs(YAML, steps, _tool("sms", sms))
    rt, http = _rt(yaml, http=Http(503))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    said = await rt.redirect("b.confirm", "go")
    assert http.sent == (["sms"] if requires else ["sms", "book"])
    assert ("Booked for Asha." in said) is not requires


@pytest.mark.parametrize("once", [False, True])
async def test_booking_in_a_log_without_details_is_known(once: bool) -> None:
    """Logged before requests carried their details."""
    yaml = _stays_open(YAML)
    if once:
        needs = "    requires: [name, date]\n"
        yaml = _swap(yaml, needs, needs + "    run_once: true\n")
    rt, _ = await _booking(yaml)
    old = EventLog()
    for e in _restored(rt.log).events:
        if isinstance(e, ToolCallEvent):
            e = e.model_copy(update={"details": None, "matches": None})
        old.append(e.model_copy(update={"version": 0}))
    rt, http = _rt(yaml, http=Http())
    rt.log = old
    assert not _untrue(rt)
    await rt.redirect("b.collect", "wait")
    await rt.redirect("b.confirm", "go on")
    assert http.sent == [] and rt.state.tool_results["booking"].ok
    assert not _untrue(rt)


def test_loader_warns_about_details_that_do_not_tell_requests_apart(caplog) -> None:
    Playbook.from_yaml(_step_runs(YAML, "[{tool: create_booking}]"))
    assert "not listed" not in caplog.text
    body = 'date: "{{ slots.date }}"'
    yaml = _swap(YAML, body, body + ', guests: "{{ slots.guests or 2 }}"')
    Playbook.from_yaml(yaml)
    assert "sends ['guests'], not listed in its `requires`" in caplog.text
    caplog.clear()
    free = body + ', at: "{{ results.slots.data.first }}"'
    yaml = _swap(YAML, "https://api.test/book", "https://slots.example.com/book")
    Playbook.from_yaml(_swap(yaml, body, free))
    assert "not listed" not in caplog.text


@pytest.mark.parametrize("before", [False, True])
def test_loader_warns_when_a_later_tool_rewrites_a_detail(before, caplog) -> None:
    steps = "[{tool: crm}, {tool: create_booking}]" if before else THEN_CRM
    Playbook.from_yaml(_step_runs(YAML, steps, CRM))
    warned = "'crm' changes ['name'], which 'create_booking' before it" in caplog.text
    assert warned is not before
