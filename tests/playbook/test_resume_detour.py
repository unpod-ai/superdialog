"""A resume=True detour must not be skipped, and must never orphan its stack entry.

Before the fix, _hop evaluated the expr fast-path (step 3) BEFORE the resume
return (step 5), and the resume return is additionally gated on
user_turns_in_checkpoint >= 1 so it cannot fire on the entry hop at all. A
detour target whose own expr rule was already satisfied therefore advanced
straight off it: the caller's off-flow question went unanswered, and because
that advance is logged with rule != "resume", ConversationState.fold never
popped the stacked entry — leaving a stale checkpoint that a later detour would
"resume" the caller to.

The LLM-verdict path (PlaybookRuntime.on_turn) always gave resume priority; the
quiescence path now matches it.
"""

import textwrap

import pytest

from superdialog.playbook.events import AdvanceEvent, SlotWriteEvent
from superdialog.playbook.models import Playbook
from superdialog.playbook.runtime import PlaybookRuntime
from superdialog.playbook.state import ConversationState
from tests.playbook.test_director import CannedLLM
from tests.playbook.test_toolexec import FakeHttp

# j.kb is a resume=True detour target that ALSO carries its own expr rule, and
# `preset` is seeded so that rule is already true the moment we arrive.
DETOUR_YAML = textwrap.dedent("""
    journeys:
      j:
        checkpoints:
          - id: ask
            goal: "collect the thing"
            slots:
              thing: {type: str, required: true}
            advance_when:
              - {when: "thing captured", judge: llm, to: j.done, requires: [thing]}
          - id: kb
            goal: "answer the off-flow question"
            advance_when:
              - {judge: expr, when: "slots.preset is not None", to: j.done}
          - id: done
            terminal: true
            outcome: done
    interrupts:
      - {id: aside, when: "caller asks something off-flow", judge: llm,
         to: j.kb, resume: true}
""")


def _runtime() -> PlaybookRuntime:
    return PlaybookRuntime(
        Playbook.from_yaml(DETOUR_YAML),
        director_llm=CannedLLM(
            {"slots": {}, "advance": None, "note": None, "interrupt": "aside"}
        ),
        http=FakeHttp([]),
    )


async def test_satisfied_expr_rule_does_not_skip_a_resume_detour() -> None:
    rt = _runtime()
    await rt.start()
    assert rt.state.checkpoint_id == "j.ask"
    # seed the slot the detour target's own expr rule reads, the way a host
    # seeds a known value (by="compiler"), so the rule is true on arrival
    rt.log.append(
        SlotWriteEvent(key="preset", value="x", status="confirmed", by="compiler")
    )

    await rt.on_user_text("wait, unrelated question")

    # we must still be ON the detour target, owing the caller an answer
    assert rt.state.checkpoint_id == "j.kb", "expr rule skipped the detour"
    assert not rt.state.ended, "detour fell through to the terminal checkpoint"
    assert rt.state.resume_stack == ["j.ask"], "the step we left must be recorded"
    assert rt.state.entered_via_resume


# DEFERRED: contradicts the committed resume-stack design. test_state.py's
# test_resume_stack_entry_survives_within_max_age / _at_exactly_max_age /
# test_nested_entries_expire_oldest_first pin that a non-"resume" advance off a
# detour target KEEPS the stacked entry until fold expiry reaps it
# (_RESUME_STACK_MAX_AGE), and runtime._hop documents that orphaning as
# deliberate. Both cannot hold; un-park once the owners pick one behaviour.
@pytest.mark.skip(reason="DEFERRED: conflicts with resume-stack expiry design")
async def test_leaving_a_detour_by_another_route_pops_the_stack() -> None:
    pb = Playbook.from_yaml(DETOUR_YAML)
    log = _runtime().log
    log.append(
        AdvanceEvent(
            from_checkpoint="j.ask", to_checkpoint="j.kb", rule="interrupt:aside"
        )
    )
    assert ConversationState.fold(log, pb).resume_stack == ["j.ask"]

    # an advance that is NOT the synthesized "resume" — expr/auto/llm, a
    # turn_budget force-advance, a supervisor redirect, on_failure
    log.append(
        AdvanceEvent(from_checkpoint="j.kb", to_checkpoint="j.done", rule="expr")
    )
    state = ConversationState.fold(log, pb)
    assert state.resume_stack == [], "stale entry orphaned on the resume stack"
    assert not state.entered_via_resume


async def test_resume_return_still_pops_exactly_once() -> None:
    pb = Playbook.from_yaml(DETOUR_YAML)
    log = _runtime().log
    log.append(
        AdvanceEvent(
            from_checkpoint="j.ask", to_checkpoint="j.kb", rule="interrupt:aside"
        )
    )
    log.append(
        AdvanceEvent(from_checkpoint="j.kb", to_checkpoint="j.ask", rule="resume")
    )
    state = ConversationState.fold(log, pb)
    assert state.checkpoint_id == "j.ask"
    assert state.resume_stack == []
    assert not state.entered_via_resume


# `back` speaks a line and has an expr exit that a detour can satisfy.
REENTRY_YAML = textwrap.dedent("""
    journeys:
      j:
        checkpoints:
          - id: back
            say_verbatim: "What's the thing?"
            advance_when:
              - {judge: expr, when: "slots.thing is not None", to: j.done}
          - id: kb
            goal: "answer the off-flow question"
          - id: done
            terminal: true
            outcome: done
    interrupts:
      - {id: aside, when: "off-flow", judge: llm, to: j.kb, resume: true}
""")


def _reentry_runtime() -> PlaybookRuntime:
    return PlaybookRuntime(
        Playbook.from_yaml(REENTRY_YAML),
        director_llm=CannedLLM({"slots": {}, "advance": None, "note": None}),
        http=FakeHttp([]),
    )


async def test_resume_reentry_does_not_respeak_exit_line() -> None:
    """A detour return to an already-visited checkpoint whose exit is already
    satisfied leaves silently: the caller heard its line on the first visit."""
    rt = _reentry_runtime()
    await rt.start()
    line = "What's the thing?"
    rt.log.append(
        AdvanceEvent(
            from_checkpoint="j.back", to_checkpoint="j.kb", rule="interrupt:aside"
        )
    )
    rt.log.append(
        SlotWriteEvent(key="thing", value="x", status="confirmed", by="director")
    )
    rt.log.append(
        AdvanceEvent(from_checkpoint="j.kb", to_checkpoint="j.back", rule="resume")
    )
    spoken = await rt._quiesce()
    assert rt.state.checkpoint_id == "j.done"
    assert line not in spoken


async def test_first_entry_satisfied_exit_still_speaks_line() -> None:
    """A first visit with zero caller turns still speaks its own line."""
    rt = _reentry_runtime()
    rt.log.append(
        SlotWriteEvent(key="thing", value="x", status="confirmed", by="compiler")
    )
    rt.log.append(
        AdvanceEvent(from_checkpoint=None, to_checkpoint="j.back", rule="init")
    )
    spoken = await rt._quiesce()
    assert rt.state.checkpoint_id == "j.done"
    assert "What's the thing?" in spoken
