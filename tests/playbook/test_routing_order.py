"""Who decides the next step when rules, the verdict and interrupts disagree.

One caller turn can make an expr rule true, fire an interrupt and draw a plain
advance from the LLM. These pin which one wins, that a caller on a detour is
heard before the call moves on, that a pipeline result counts only for the visit
that produced it, and that only a plain goodbye waits for one more question.
"""

import json
import textwrap

import anyio
import pytest

from superdialog.playbook.runtime import PlaybookRuntime
from tests.playbook.test_director import CannedLLM
from tests.playbook.test_intercept import _AllowLLM
from tests.playbook.test_tool_requires import _IDLE, YAML, _rt, _swap, _write

ROUTES = textwrap.dedent("""
    journeys:
      m:
        checkpoints:
          - id: offer
            goal: "Offer the visit"
            slots:
              answer: {type: enum, values: [accepts, declines], required: true}
              phone: {type: str, required: true}
            advance_when:
              - {when: "slots.answer == 'accepts'", judge: expr, to: m.visit}
              - {when: "caller refuses", judge: llm, to: m.refused}
          - id: price
            goal: "Answer the price question"
            advance_when:
              - {when: "slots.answer == 'accepts'", judge: expr, to: m.visit}
              - {when: "caller refuses", judge: llm, to: m.refused}
          - {id: visit, goal: "Plan the visit"}
          - {id: refused, goal: "Ask why"}
          - {id: removed, terminal: true, outcome: opted_out}
          - {id: close, terminal: true, outcome: closed}
    interrupts:
      - {id: price, when: "asks the price", judge: llm, to: m.price, resume: true}
      - {id: goodbye, when: "caller says goodbye", judge: llm, to: m.close}
      - {id: opt_out, when: "wants no more calls, not just a goodbye",
         judge: llm, to: m.removed}
      - {id: person, when: "asks for a person", judge: llm, to: m.close}
""")
SIMPLE = textwrap.dedent("""
    playbook:
      - id: offer
        say: "Offer the visit."
        collect: [visit]
        done_when: "Caller accepts."
        branches:
          - {when: "Caller declines.", to: callback}
      - {id: plan, say: "Plan the visit.", done_when: "Planned."}
      - {id: callback, say: "Offer a callback.", done_when: "Agreed."}
      - {id: end, say: "Close.", terminal: true}
""")
_RULE = "\"slots.answer == 'accepts'\", judge: expr, to: m.visit"
_ACCEPTS = {**_IDLE, "slots": {"answer": "accepts"}}


async def _turn(
    verdict: dict, text: str, yaml: str = ROUTES, **slots: str
) -> tuple[PlaybookRuntime, CannedLLM]:
    """One caller turn on the first step, with ``slots`` known before it."""
    rt, _ = _rt(yaml)
    llm = rt._director._llm = CannedLLM(verdict)
    await rt.start()
    for key, value in slots.items():
        _write(rt, key, value)
    await rt.on_user_text(text)
    return rt, llm


# -- a rule that became true this turn ---------------------------------------


async def test_rule_made_true_this_turn_beats_the_llm_advance() -> None:
    rt, _ = await _turn({**_ACCEPTS, "advance": "m.refused"}, "yes, I will come")
    assert rt.state.checkpoint_id == "m.visit"


async def test_interrupt_beats_a_rule_made_true_this_turn() -> None:
    verdict = {**_ACCEPTS, "interrupt": "opt_out"}
    rt, _ = await _turn(verdict, "yes, but do not call me again")
    assert rt.state.outcome == "opted_out"


async def test_goodbye_beats_a_rule_made_true_this_turn() -> None:
    """The rule would move the call on and wipe the one-more-question note."""
    rt, _ = await _turn({**_ACCEPTS, "interrupt": "goodbye"}, "I will come, bye")
    assert rt.state.outcome == "closed"


async def test_rule_true_before_the_turn_does_not_discard_a_refusal() -> None:
    """The rule only waited for its `requires`: nothing said now made it true."""
    yaml = _swap(ROUTES, _RULE, f"{_RULE}, requires: [phone]")
    refuses = {**_IDLE, "advance": "m.refused"}
    rt, _ = await _turn(refuses, "I don't want to book", yaml, answer="accepts")
    assert rt.state.checkpoint_id == "m.refused"


async def test_rule_whose_requires_is_met_now_does_not_discard_a_refusal() -> None:
    """They accepted earlier. Giving the phone number is not a second yes."""
    yaml = _swap(ROUTES, _RULE, f"{_RULE}, requires: [phone]")
    refuses = {**_IDLE, "slots": {"phone": "home"}, "advance": "m.refused"}
    text = "my number is home, but don't book it"
    rt, _ = await _turn(refuses, text, yaml, answer="accepts")
    assert rt.state.checkpoint_id == "m.refused"


async def test_rule_and_llm_on_the_same_target_keep_the_llm_rule_writes() -> None:
    """Nothing to overrule: what the LLM's rule sets must not get lost."""
    yaml = _swap(
        ROUTES,
        "advance_when:\n",
        "advance_when:\n"
        '          - {when: "accepts, wants messages", judge: llm, to: m.visit,\n'
        "             set: {consent: true}}\n",
    )
    rt, _ = await _turn({**_ACCEPTS, "advance": "m.visit"}, "yes, message me", yaml)
    assert rt.state.checkpoint_id == "m.visit"
    assert rt.state.slot_value("consent") is True


async def test_rule_made_true_still_waits_for_its_requires() -> None:
    yaml = _swap(ROUTES, _RULE, f"{_RULE}, requires: [answer]")
    yaml = _swap(yaml, "answer: {type: enum,", "answer: {type: enum, gate: hard,")
    rt, _ = await _turn({**_ACCEPTS, "advance": "m.refused"}, "yes", yaml)
    assert rt.state.checkpoint_id == "m.refused"


async def test_yes_no_answer_beats_the_llm_advance() -> None:
    yaml = _swap(ROUTES, "enum, values: [accepts, declines]", "bool")
    yaml = _swap(yaml, "slots.answer == 'accepts'", "slots.answer")
    verdict = {**_IDLE, "slots": {"answer": True}, "advance": "m.refused"}
    rt, _ = await _turn(verdict, "yes, I will come", yaml)
    assert rt.state.checkpoint_id == "m.visit"


async def test_rule_is_not_made_true_by_a_value_the_same_turn_wiped() -> None:
    """The new phone drops the answer given for the old one."""
    rule = "slots.phone == 'home' and slots.answer == 'declines'"
    yaml = _swap(ROUTES, "slots.answer == 'accepts'", rule)
    yaml = _swap(
        yaml, "phone: {type: str,", "phone: {type: str, invalidates: [answer],"
    )
    verdict = {**_IDLE, "slots": {"phone": "home"}, "advance": "m.refused"}
    rt, _ = await _turn(verdict, "no, the home phone", yaml, answer="declines")
    assert rt.state.checkpoint_id == "m.refused"


async def test_rule_made_true_does_not_overtake_a_tool_still_to_run() -> None:
    """The booking was refused and waits. The caller may leave it, but a rule
    must not take the call to the success step past it."""
    yaml = _swap(
        YAML,
        '- {when: "pipeline.ok", judge: expr, to: b.close}',
        "- {when: \"slots.name == 'Ravi'\", judge: expr, to: b.close}\n"
        '          - {when: "wants to start over", judge: llm, to: b.collect}',
    )
    rt, http = _rt(yaml, intercept_llm=_AllowLLM(False))
    await rt.start()
    _write(rt, "name", "Asha")
    _write(rt, "date", "2027-01-05")
    await rt.redirect("b.confirm", "ready")
    rt._director._llm = CannedLLM(
        {**_IDLE, "slots": {"name": "Ravi"}, "advance": "b.collect"}
    )
    await rt.on_user_text("start over, the name is Ravi")
    assert rt.state.checkpoint_id == "b.collect"
    assert http.calls == []


@pytest.mark.parametrize("target", ["b.confirm", "b.collect"])
async def test_rule_made_true_does_not_overtake_a_tool_without_requires(
    target: str,
) -> None:
    """It was refused until the consent is in, and runs before the rules do."""
    yaml = _swap(YAML, "irreversible\n    requires: [name, date]\n", "compensable\n")
    yaml = _swap(yaml, "gate: hard", "gate: soft")
    yaml = _swap(
        yaml,
        '- {when: "pipeline.ok", judge: expr, to: b.close}',
        "- {when: \"slots.consent == 'yes'\", judge: expr, to: b.close}\n"
        '          - {when: "wants to start over", judge: llm, to: b.collect}\n'
        "        slots: {consent: {type: str, required: true}}",
    )
    rt, http = _rt(yaml, intercept_llm=_AllowLLM(True))
    await rt.start()
    await rt.redirect("b.confirm", "ready")
    assert http.calls == []
    verdict = {**_IDLE, "slots": {"consent": "yes"}, "advance": target}
    rt._director._llm = CannedLLM(verdict)
    await rt.on_user_text("yes, book it")
    # Naming the current step means "stay": the tool runs, then the rule.
    booked = target == "b.confirm"
    assert (rt.state.checkpoint_id == "b.close") is booked
    assert len(http.calls) == booked


async def test_filled_slot_does_not_overrule_the_llm_advance() -> None:
    """Any phone number makes the rule true, so it does not mean a yes."""
    yaml = _swap(ROUTES, "slots.answer == 'accepts'", "slots.phone is not None")
    verdict = {**_IDLE, "slots": {"phone": "home"}, "advance": "m.refused"}
    rt, _ = await _turn(verdict, "my number is home, but don't book it", yaml)
    assert rt.state.checkpoint_id == "m.refused"


async def test_detected_language_does_not_overrule_the_llm_advance() -> None:
    """The engine fills this slot itself: the caller did not answer with it."""
    yaml = _swap(ROUTES, "phone: {", "preferred_language: {")
    rule = "slots.preferred_language == 'Hindi'"
    yaml = _swap(yaml, "slots.answer == 'accepts'", rule)
    rt, _ = _rt(yaml)
    rt._director._llm = CannedLLM({**_IDLE, "advance": "m.refused"})
    await rt.start()
    await rt.on_user_text("मुझे नहीं चाहिए", language="hi-IN")
    assert rt.state.slot_value("preferred_language") == "Hindi"
    assert rt.state.checkpoint_id == "m.refused"


async def test_captured_slot_does_not_overrule_a_simple_format_branch() -> None:
    """A filled slot does not say which way the caller answered."""
    refuses = {**_IDLE, "slots": {"visit": "no"}, "advance": "main.callback"}
    rt, _ = await _turn(refuses, "no", SIMPLE)
    assert rt.state.checkpoint_id == "main.callback"
    rt, _ = await _turn({**refuses, "advance": None}, "no", SIMPLE)
    assert rt.state.checkpoint_id == "main.plan"


async def test_ordinary_step_with_a_true_rule_costs_no_model_call() -> None:
    refuses = {**_IDLE, "advance": "m.refused"}
    rt, llm = await _turn(refuses, "hello", answer="accepts")
    assert rt.state.checkpoint_id == "m.visit"
    assert llm.calls == []


# -- the caller is heard at a detour -----------------------------------------


async def _at_detour(
    verdict: dict, text: str, yaml: str = ROUTES
) -> tuple[PlaybookRuntime, CannedLLM]:
    """One caller turn at the price detour, whose rule was already true."""
    rt, _ = await _turn({**_IDLE, "interrupt": "price"}, "how much is it?", yaml)
    _write(rt, "answer", "accepts")
    assert rt.state.checkpoint_id == "m.price"
    llm = rt._director._llm = CannedLLM(verdict)
    await rt.on_user_text(text)
    return rt, llm


@pytest.mark.parametrize(
    ("interrupt", "text", "outcome"),
    [
        ("opt_out", "do not call me again", "opted_out"),
        ("goodbye", "ok bye", "closed"),
    ],
)
async def test_interrupt_at_a_detour_is_heard(
    interrupt: str, text: str, outcome: str
) -> None:
    rt, _ = await _at_detour({**_IDLE, "interrupt": interrupt}, text)
    assert rt.state.outcome == outcome


async def test_refusal_at_a_detour_is_heard() -> None:
    rt, _ = await _at_detour({**_IDLE, "advance": "m.refused"}, "then I won't come")
    assert rt.state.checkpoint_id == "m.refused"


async def test_correction_at_a_detour_lands_before_the_rule_is_applied() -> None:
    verdict = {
        **_IDLE,
        "slots": {"answer": "declines"},
        "spans": {"answer": "I won't come"},
    }
    rt, _ = await _at_detour(verdict, "then I won't come")
    assert rt.state.slot_value("answer") == "declines"
    # The rule is no longer true, so the call returns to the step it left.
    assert rt.state.checkpoint_id == "m.offer"


async def test_second_rule_true_before_the_turn_does_not_discard_a_refusal() -> None:
    """The correction makes the first rule false; the next one held all along."""
    detour = 'goal: "Answer the price question"\n        advance_when:\n'
    first = (
        "          - {when: \"slots.answer == 'accepts'\", judge: expr, to: m.visit}\n"
    )
    second = (
        "          - {when: \"slots.answer in ['accepts', 'declines']\","
        " judge: expr, to: m.offer}\n"
    )
    yaml = _swap(ROUTES, detour + first, detour + first + second)
    verdict = {**_IDLE, "slots": {"answer": "declines"}, "advance": "m.refused"}
    rt, _ = await _at_detour(verdict, "then I won't come", yaml)
    assert rt.state.checkpoint_id == "m.refused"


async def test_detour_goes_on_as_before_when_nothing_else_routed() -> None:
    rt, llm = await _at_detour(_IDLE, "ok")
    assert rt.state.checkpoint_id == "m.visit"
    assert len(llm.calls) == 1


async def test_detour_goes_on_as_before_when_the_verdict_fails() -> None:
    rt, _ = await _at_detour([], "ok")  # not a verdict: the Director degrades
    assert rt.state.checkpoint_id == "m.visit"


async def test_detour_whose_tool_still_waits_returns_as_before() -> None:
    """Its rule waits for the tool, so it is no way out."""
    detour = 'goal: "Answer the price question"\n'
    asks = (
        "        pipeline: post\n"
        "        slots: {address: {type: str, required: true}}\n"
    )
    tools = (
        "tools:\n  - {id: post, method: POST, url: 'https://api.test/post', "
        "tier: compensable, requires: [phone]}\n"
        "pipelines:\n  - {id: post, steps: [{tool: post}]}\n"
    )
    yaml = _swap(ROUTES, detour, detour + asks) + tools
    ask = {**_IDLE, "interrupt": "price"}
    rt, _ = await _turn(ask, "post me the prices", yaml, phone="home")
    assert rt.state.checkpoint_id == "m.price"
    _write(rt, "answer", "accepts")
    rt._director._llm = CannedLLM(_IDLE)
    await rt.on_user_text("never mind, let's go on")
    assert "m.price" in rt.state.completed


async def test_follow_up_question_keeps_the_detour_open_for_that_turn() -> None:
    rt, _ = await _at_detour({**_IDLE, "interrupt": "price"}, "and for two?")
    assert rt.state.checkpoint_id == "m.price"
    rt._director._llm = CannedLLM(_IDLE)
    await rt.on_user_text("ok, thanks")
    assert rt.state.checkpoint_id == "m.visit"


async def test_slot_given_while_asking_again_still_leaves_the_detour() -> None:
    """Only a rule that held before the caller spoke has to wait."""
    rt, _ = await _turn({**_IDLE, "interrupt": "price"}, "how much is it?")
    rt._director._llm = CannedLLM({**_ACCEPTS, "interrupt": "price"})
    await rt.on_user_text("at that price, I will come")
    assert rt.state.checkpoint_id == "m.visit"


class _SlowLLM:
    """Answers by what the caller said last, each after its own delay."""

    def __init__(self, replies: dict[str, tuple[float, dict]]) -> None:
        self._replies = replies

    async def complete(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        prompt = messages[-1]["content"]
        said = max(self._replies, key=prompt.rfind)
        delay, verdict = self._replies[said]
        await anyio.sleep(delay)
        return json.dumps(verdict)


@pytest.mark.parametrize(
    ("second", "ends_at", "sent"),
    [
        (_IDLE, "m.visit", 1),
        ({**_IDLE, "advance": "m.refused"}, "m.refused", 0),
        ({**_IDLE, "interrupt": "parking"}, "m.parking", 0),  # not answered yet
    ],
)
async def test_detour_is_left_once_when_two_turns_overlap(
    second: dict, ends_at: str, sent: int
) -> None:
    """The older verdict lands last, on a call that has already moved on."""
    yaml = _swap(ROUTES, "{id: visit,", "{id: visit, pipeline: book,")
    parking = f'{{id: parking, goal: "Say where", advance_when: [{{when: {_RULE}}}]}}'
    yaml = _swap(yaml, "- {id: refused,", f"- {parking}\n      - {{id: refused,")
    yaml = _swap(
        yaml,
        "interrupts:\n",
        "interrupts:\n  - {id: parking, when: asks about parking, judge: llm,\n"
        "     to: m.parking, resume: true}\n",
    )
    yaml += textwrap.dedent("""
        tools:
          - {id: create_booking, method: POST, url: "https://api.test/book"}
        pipelines:
          - {id: book, steps: [{tool: create_booking}]}
    """)
    rt, http = _rt(yaml)
    rt._director._llm = CannedLLM({**_IDLE, "interrupt": "price"})
    await rt.start()
    await rt.on_user_text("how much is it?")
    _write(rt, "answer", "accepts")
    rt._director._llm = _SlowLLM({"okay then": (0.1, _IDLE), "well": (0.01, second)})
    async with anyio.create_task_group() as tg:
        tg.start_soon(rt.on_user_text, "okay then")
        await anyio.sleep(0.01)
        tg.start_soon(rt.on_user_text, "well")
    assert rt.state.checkpoint_id == ends_at
    assert len(http.calls) == sent


async def test_refused_tool_does_not_trap_the_caller_at_a_detour() -> None:
    yaml = _swap(
        ROUTES,
        'goal: "Answer the price question"\n',
        'goal: "Answer the price question"\n        pipeline: quote\n'
        "        slots: {size: {type: str, required: true}}\n",
    )
    yaml += textwrap.dedent("""
        tools:
          - {id: send_quote, method: POST, url: "https://api.test/quote",
             tier: compensable}
        pipelines:
          - {id: quote, steps: [{tool: send_quote}]}
    """)
    rt, http = _rt(yaml, intercept_llm=_AllowLLM(False))
    rt._director._llm = CannedLLM({**_IDLE, "interrupt": "price"})
    await rt.start()
    _write(rt, "phone", "home")
    await rt.on_user_text("how much is it?")
    _write(rt, "answer", "accepts")
    rt._director._llm = CannedLLM(_IDLE)
    await rt.on_user_text("ok, thanks")
    assert rt.state.checkpoint_id == "m.visit"
    assert http.calls == []


# -- a pipeline result counts for one visit ----------------------------------

_LOOKUP_STEP = """\
      - id: lookup
        goal: "Find a free slot"
        pipeline: free
        advance_when:
          - {when: "pipeline.ok", judge: expr, to: b.confirm}
      - id: confirm
"""
_LOOKUP_TOOL = """\
tools:
  - {id: find_free, url: "https://api.test/free", store_response_as: free}
"""


@pytest.mark.parametrize("own_pipeline", [True, False])
async def test_result_of_an_earlier_step_does_not_pass_for_this_one(
    own_pipeline: bool,
) -> None:
    """The look-up worked, the booking never ran: the call must not end booked. A
    step without a pipeline has none to run: it still routes on the last one."""
    yaml = _swap(YAML, "irreversible\n    requires: [name, date]\n", "compensable\n")
    yaml = _swap(yaml, "      - id: confirm\n", _LOOKUP_STEP)
    yaml = _swap(yaml, "tools:\n", _LOOKUP_TOOL)
    yaml = _swap(
        yaml, "pipelines:\n", "pipelines:\n  - {id: free, steps: [{tool: find_free}]}\n"
    )
    # The booking waits for a detail of its own step.
    waits = (
        "        pipeline: book\n        slots: {size: {type: str, required: true}}\n"
    )
    yaml = _swap(yaml, "        pipeline: book\n", waits if own_pipeline else "")
    rt, http = _rt(yaml)
    await rt.start()
    await rt.redirect("b.lookup", "ready")
    assert [c["url"] for c in http.calls] == ["https://api.test/free"]
    assert rt.state.ended is not own_pipeline


# -- one more question delays a plain goodbye, nothing else -------------------


@pytest.mark.parametrize(
    ("interrupt", "text", "outcome"),
    [
        ("opt_out", "do not call me again", "opted_out"),
        ("opt_out", "please delete my number", "opted_out"),
        ("person", "get me a person, bye", "closed"),
        # A playbook may route opt-outs through its goodbye interrupt.
        ("goodbye", "stop calling me", "closed"),
        ("goodbye", "I'm not interested, bye", "closed"),
        ("goodbye", "मुझे कॉल मत करना, बाय", "closed"),
        ("goodbye", "please don't ever ring me again, bye", "closed"),
        ("goodbye", "no more calls please, bye", "closed"),
        ("goodbye", "take my number off your list, bye", "closed"),
        ("goodbye", "mujhe interest nahi hai, bye", "closed"),
        # Its own interrupt needs no such phrase, whatever its `when` mentions.
        ("opt_out", "leave me alone for good, bye", "opted_out"),
    ],
)
async def test_opt_out_is_not_delayed_for_one_more_question(
    interrupt: str, text: str, outcome: str
) -> None:
    verdict = {**_IDLE, "interrupt": interrupt}
    rt, _ = await _turn(verdict, text, phone="home")
    assert rt.state.outcome == outcome


async def test_opt_out_listed_before_the_goodbye_is_not_taken_for_it() -> None:
    goodbye = (
        '  - {id: goodbye, when: "caller says goodbye", judge: llm, to: m.close}\n'
    )
    yaml = _swap(ROUTES, goodbye, "") + goodbye
    verdict = {**_IDLE, "interrupt": "opt_out"}
    rt, _ = await _turn(verdict, "do not call me again", yaml, phone="home")
    assert rt.state.outcome == "opted_out"


@pytest.mark.parametrize("text", ["ok bye", "no, call me later, bye"])
async def test_plain_goodbye_is_still_delayed_once(text: str) -> None:
    rt, _ = await _turn({**_IDLE, "interrupt": "goodbye"}, text, phone="home")
    assert not rt.state.ended
    assert "answer" in (rt.state.steering_note or "")
    await rt.on_user_text("bye")
    assert rt.state.outcome == "closed"
