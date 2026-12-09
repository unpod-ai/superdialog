"""Per-slot gate policy + fast-classifier release (capability ``dialogue-gate-policy``).

Covers the Director side (tasks 4.3, 6.3): per-slot confirm-vs-fill decisions,
default-soft backward compatibility, and the confidence-driven fast verdict with
its deny list for known hard gates. Talker-side onset/split tests live in
``test_talker.py``.
"""

from __future__ import annotations

import json
import textwrap

from superdialog.playbook.director import Director, _is_known_hard_gate
from superdialog.playbook.events import (
    AdvanceEvent,
    EventLog,
    SlotWriteEvent,
    SteeringNoteEvent,
    UtteranceEvent,
)
from superdialog.playbook.models import Playbook
from superdialog.playbook.state import ConversationState, SlotValue


class CannedLLM:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls: list[list[dict]] = []

    async def complete(self, messages, **kwargs) -> str:
        self.calls.append(messages)
        return json.dumps(self.payload)


# A soft checkpoint with one risky slot (phone) annotated hard per-slot.
PER_SLOT_YAML = textwrap.dedent("""
    journeys:
      intake:
        checkpoints:
          - id: collect
            goal: "Collect name and phone"
            gate: soft
            slots:
              name: {type: str}
              phone: {type: str, gate: hard}
            advance_when:
              - {when: "both given", judge: llm, to: intake.done,
                 requires: [name, phone]}
          - id: done
            terminal: true
""")

# A hard checkpoint with one low-risk slot (nickname) annotated soft per-slot.
SOFT_SLOT_YAML = textwrap.dedent("""
    journeys:
      pay:
        checkpoints:
          - id: verify
            gate: hard
            slots:
              otp: {type: str}
              nickname: {type: str, gate: soft}
            advance_when:
              - {when: "nickname given", judge: llm, to: pay.done,
                 requires: [nickname]}
          - id: done
            terminal: true
""")

# A non-sensitive hard slot eligible for confidence-based fast release.
QUANTITY_YAML = textwrap.dedent("""
    journeys:
      order:
        checkpoints:
          - id: ask
            gate: hard
            slots:
              quantity: {type: int}
            advance_when:
              - {when: "quantity given", judge: llm, to: order.done,
                 requires: [quantity]}
          - id: done
            terminal: true
""")


def _state(pb: Playbook, checkpoint: str, user: str) -> ConversationState:
    log = EventLog()
    log.append(
        AdvanceEvent(from_checkpoint=None, to_checkpoint=checkpoint, rule="init")
    )
    log.append(UtteranceEvent(role="user", text=user))
    return ConversationState.fold(log, playbook=pb)


def _writes(decision) -> dict[str, SlotWriteEvent]:
    return {e.key: e for e in decision.events if isinstance(e, SlotWriteEvent)}


def _advances(decision) -> list[AdvanceEvent]:
    return [e for e in decision.events if isinstance(e, AdvanceEvent)]


# ---------------------------------------------------------------------------
# Task 4.3 — per-slot gate decisions
# ---------------------------------------------------------------------------


async def test_risky_slot_not_confirmed_blocks_advance() -> None:
    """A per-slot-hard phone is provisional and gates advance until confirmed."""
    pb = Playbook.from_yaml(PER_SLOT_YAML)
    state = _state(pb, "intake.collect", "I'm Sam, 555-0100")
    llm = CannedLLM(
        {"slots": {"name": "Sam", "phone": "555-0100"}, "advance": "intake.done"}
    )
    decision = await Director(pb, llm).evaluate(state)
    writes = _writes(decision)
    assert writes["name"].status == "confirmed"  # low-risk slot
    assert writes["phone"].status == "provisional"  # risky slot, not yet confirmed
    assert not _advances(decision)  # phone unconfirmed -> blocked
    notes = [e for e in decision.events if e.type == "steering_note"]
    assert notes and "confirmation" in notes[0].text and "phone" in notes[0].text
    assert "name" not in notes[0].text  # the filled low-risk slot is not flagged


async def test_risky_slot_advances_once_confirmed() -> None:
    """With the phone pre-confirmed, the verdict may advance."""
    pb = Playbook.from_yaml(PER_SLOT_YAML)
    state = _state(pb, "intake.collect", "yes that's right")
    state.slots["phone"] = SlotValue(
        value="555-0100", status="confirmed", by="tool", version=1
    )
    llm = CannedLLM({"slots": {"name": "Sam"}, "advance": "intake.done"})
    decision = await Director(pb, llm).evaluate(state)
    adv = _advances(decision)
    assert adv and adv[0].to_checkpoint == "intake.done"


async def test_low_risk_slot_advances_in_hard_checkpoint() -> None:
    """A per-slot-soft slot advances on a provisional fill even in a hard cp."""
    pb = Playbook.from_yaml(SOFT_SLOT_YAML)
    state = _state(pb, "pay.verify", "call me Sammy")
    llm = CannedLLM({"slots": {"nickname": "Sammy"}, "advance": "pay.done"})
    decision = await Director(pb, llm).evaluate(state)
    writes = _writes(decision)
    assert writes["nickname"].status == "confirmed"  # soft override beats hard cp
    adv = _advances(decision)
    assert adv and adv[0].to_checkpoint == "pay.done"


async def test_unannotated_slot_inherits_checkpoint_gate() -> None:
    """No per-slot annotation -> the slot follows the checkpoint gate (default)."""
    director = Director(Playbook.from_yaml(SOFT_SLOT_YAML), CannedLLM({}))
    cp = director._pb.checkpoint("pay.verify")
    assert director._slot_gate("otp", cp) == "hard"  # inherits cp gate
    assert director._slot_gate("nickname", cp) == "soft"  # per-slot override


# A checkpoint with NO authored gate: Checkpoint.gate defaults to "hard" (Talker
# barrier), but its unannotated slots must not inherit that implicit default.
IMPLICIT_GATE_YAML = textwrap.dedent("""
    journeys:
      book:
        checkpoints:
          - id: collect
            slots:
              name: {type: str}
              service: {type: str}
            advance_when:
              - {when: "name and service given", judge: llm, to: book.done,
                 requires: [name, service]}
          - id: done
            terminal: true
""")


async def test_unannotated_slot_ignores_implicit_checkpoint_gate() -> None:
    """Implicit cp gate (not authored) -> unannotated slots are soft."""
    director = Director(Playbook.from_yaml(IMPLICIT_GATE_YAML), CannedLLM({}))
    cp = director._pb.checkpoint("book.collect")
    assert cp.gate == "hard"  # model default, still drives the Talker barrier
    assert director._slot_gate("name", cp) == "soft"


async def test_implicit_gate_checkpoint_advances_on_fill() -> None:
    """Regression: requires on unannotated slots no longer deadlock the cp."""
    pb = Playbook.from_yaml(IMPLICIT_GATE_YAML)
    state = _state(pb, "book.collect", "I'm Sam, I need a haircut")
    llm = CannedLLM(
        {"slots": {"name": "Sam", "service": "haircut"}, "advance": "book.done"}
    )
    decision = await Director(pb, llm).evaluate(state)
    writes = _writes(decision)
    assert writes["name"].status == "confirmed"
    assert writes["service"].status == "confirmed"
    adv = _advances(decision)
    assert adv and adv[0].to_checkpoint == "book.done"


# ---------------------------------------------------------------------------
# Task 6.3 — fast-classifier barrier release
# ---------------------------------------------------------------------------


async def test_high_confidence_releases_without_full_model() -> None:
    """A confident non-sensitive hard slot is confirmed in one verdict."""
    pb = Playbook.from_yaml(QUANTITY_YAML)
    state = _state(pb, "order.ask", "three please")
    llm = CannedLLM(
        {
            "slots": {"quantity": "3"},
            "confidence": {"quantity": 0.95},
            "advance": "order.done",
        }
    )
    director = Director(pb, llm, fast_release=True, fast_release_threshold=0.85)
    decision = await director.evaluate(state)
    writes = _writes(decision)
    assert writes["quantity"].status == "confirmed"  # fast release
    adv = _advances(decision)
    assert adv and adv[0].to_checkpoint == "order.done"


async def test_low_confidence_escalates() -> None:
    """Below threshold -> provisional, no advance (falls through to full loop)."""
    pb = Playbook.from_yaml(QUANTITY_YAML)
    state = _state(pb, "order.ask", "maybe three?")
    llm = CannedLLM(
        {
            "slots": {"quantity": "3"},
            "confidence": {"quantity": 0.4},
            "advance": "order.done",
        }
    )
    director = Director(pb, llm, fast_release=True, fast_release_threshold=0.85)
    decision = await director.evaluate(state)
    assert _writes(decision)["quantity"].status == "provisional"
    assert not _advances(decision)


async def test_known_hard_gate_never_fast_released() -> None:
    """A sensitive slot (phone) never releases on confidence alone."""
    pb = Playbook.from_yaml(PER_SLOT_YAML)
    state = _state(pb, "intake.collect", "Sam, 555-0100")
    llm = CannedLLM(
        {
            "slots": {"name": "Sam", "phone": "555-0100"},
            "confidence": {"name": 0.99, "phone": 0.99},
            "advance": "intake.done",
        }
    )
    director = Director(pb, llm, fast_release=True)
    decision = await director.evaluate(state)
    writes = _writes(decision)
    assert writes["phone"].status == "provisional"  # denied: known hard gate
    assert not _advances(decision)


async def test_fast_release_off_by_default() -> None:
    """Default Director never fast-releases even with a confidence signal."""
    pb = Playbook.from_yaml(QUANTITY_YAML)
    state = _state(pb, "order.ask", "three")
    llm = CannedLLM(
        {
            "slots": {"quantity": "3"},
            "confidence": {"quantity": 0.99},
            "advance": "order.done",
        }
    )
    decision = await Director(pb, llm).evaluate(state)  # fast_release defaults off
    assert _writes(decision)["quantity"].status == "provisional"
    assert not _advances(decision)


async def test_deny_marker_matching() -> None:
    assert _is_known_hard_gate("user_phone")
    assert _is_known_hard_gate("emailAddress")
    assert _is_known_hard_gate("payment_card")
    assert not _is_known_hard_gate("city")
    assert not _is_known_hard_gate("quantity")


async def test_confidence_requested_only_when_fast_release() -> None:
    pb = Playbook.from_yaml(QUANTITY_YAML)
    state = _state(pb, "order.ask", "three")
    plain = CannedLLM({"slots": {}, "advance": None})
    await Director(pb, plain).evaluate(state)
    assert "confidence" not in plain.calls[0][0]["content"]

    fast = CannedLLM({"slots": {}, "advance": None})
    await Director(pb, fast, fast_release=True).evaluate(state)
    assert "confidence" in fast.calls[0][0]["content"]


# ---------------------------------------------------------------------------
# Task 4.3 — date slot auto-hard-gate
# ---------------------------------------------------------------------------


def test_date_slot_auto_hard_even_in_soft_checkpoint() -> None:
    import textwrap
    yaml_text = textwrap.dedent('''
        journeys:
          j:
            checkpoints:
              - id: collect
                gate: soft
                slots:
                  when: {type: date}
              - id: done
                terminal: true
    ''')
    pb = Playbook.from_yaml(yaml_text)
    assert pb.checkpoint("j.collect").slots["when"].gate == "hard"


def test_date_slot_explicit_soft_is_respected() -> None:
    import textwrap
    yaml_text = textwrap.dedent('''
        journeys:
          j:
            checkpoints:
              - id: collect
                slots:
                  when: {type: date, gate: soft}
              - id: done
                terminal: true
    ''')
    pb = Playbook.from_yaml(yaml_text)
    assert pb.checkpoint("j.collect").slots["when"].gate == "soft"


# ---------------------------------------------------------------------------
# Read-back confirmation: a bare "yes" after the confirmation steer confirms
# the provisional hard slots that steer named.
# ---------------------------------------------------------------------------

_CONFIRM_STEER = (
    "Cannot move on yet — still need confirmation of: phone. Ask for these naturally."
)


def _readback_state(pb: Playbook, user: str, steer: str | None = _CONFIRM_STEER):
    log = EventLog()
    log.append(
        AdvanceEvent(from_checkpoint=None, to_checkpoint="intake.collect", rule="init")
    )
    log.append(UtteranceEvent(role="user", text="I'm Sam, 555-0100"))
    log.append(
        SlotWriteEvent(key="name", value="Sam", status="confirmed", by="director")
    )
    log.append(
        SlotWriteEvent(
            key="phone", value="555-0100", status="provisional", by="director"
        )
    )
    if steer is not None:
        log.append(SteeringNoteEvent(text=steer, kind="steer"))
    log.append(UtteranceEvent(role="assistant", text="That's 555-0100, right?"))
    log.append(UtteranceEvent(role="user", text=user))
    return ConversationState.fold(log, playbook=pb)


async def test_readback_affirmation_confirms_and_advances() -> None:
    pb = Playbook.from_yaml(PER_SLOT_YAML)
    state = _readback_state(pb, "yes")
    llm = CannedLLM({"slots": {"phone": "555-0100"}, "advance": "intake.done"})
    decision = await Director(pb, llm).evaluate(state)
    writes = _writes(decision)
    assert writes["phone"].status == "confirmed"
    assert writes["phone"].value == "555-0100"
    adv = _advances(decision)
    assert adv and adv[0].to_checkpoint == "intake.done"


async def test_readback_needs_a_bare_affirmation() -> None:
    """'yes, but ...' carries new content: no deterministic promotion."""
    pb = Playbook.from_yaml(PER_SLOT_YAML)
    state = _readback_state(pb, "yes but it's 555-0199")
    llm = CannedLLM({"slots": {"phone": "555-0199"}, "advance": "intake.done"})
    decision = await Director(pb, llm).evaluate(state)
    assert _writes(decision)["phone"].status == "provisional"
    assert not _advances(decision)


async def test_affirmation_without_confirm_steer_promotes_nothing() -> None:
    pb = Playbook.from_yaml(PER_SLOT_YAML)
    state = _readback_state(pb, "yes", steer=None)
    llm = CannedLLM({"slots": {}, "advance": "intake.done"})
    decision = await Director(pb, llm).evaluate(state)
    assert "phone" not in _writes(decision)
    assert not _advances(decision)


async def test_readback_without_advance_clears_stale_steer() -> None:
    """Confirmed but the verdict stays: drop the 'still need confirmation' steer."""
    pb = Playbook.from_yaml(PER_SLOT_YAML)
    state = _readback_state(pb, "yes")
    decision = await Director(pb, CannedLLM({"slots": {}})).evaluate(state)
    assert _writes(decision)["phone"].status == "confirmed"
    notes = [e for e in decision.events if isinstance(e, SteeringNoteEvent)]
    assert notes and notes[-1].text == ""


async def test_readback_skipped_on_expr_only_pass() -> None:
    pb = Playbook.from_yaml(PER_SLOT_YAML)
    state = _readback_state(pb, "yes")
    decision = await Director(pb, CannedLLM({})).evaluate(state, expr_only=True)
    assert not _writes(decision)


# ---------------------------------------------------------------------------
# Caller corrections to a confirmed hard slot ("yes" ... then a change of mind)
# ---------------------------------------------------------------------------


def _confirmed_phone_log(pb: Playbook, user: str) -> EventLog:
    log = EventLog()
    log.append(
        AdvanceEvent(from_checkpoint=None, to_checkpoint="intake.collect", rule="init")
    )
    log.append(
        SlotWriteEvent(key="phone", value="555-0100", status="confirmed", by="director")
    )
    log.append(UtteranceEvent(role="assistant", text="And your name?"))
    log.append(UtteranceEvent(role="user", text=user))
    return log


def _apply(log: EventLog, decision, pb: Playbook) -> ConversationState:
    for e in decision.events:
        log.append(e)
    return ConversationState.fold(log, playbook=pb)


async def test_anchored_correction_replaces_confirmed_slot_and_blocks() -> None:
    pb = Playbook.from_yaml(PER_SLOT_YAML)
    log = _confirmed_phone_log(pb, "Sam. Actually my number is 555-0199")
    state = ConversationState.fold(log, playbook=pb)
    llm = CannedLLM(
        {
            "slots": {"name": "Sam", "phone": "555-0199"},
            "spans": {"phone": "555-0199"},
            "advance": "intake.done",
        }
    )
    decision = await Director(pb, llm).evaluate(state)
    write = _writes(decision)["phone"]
    assert write.value == "555-0199"
    assert write.status == "provisional"
    assert write.correction is True
    assert not _advances(decision)  # the corrected value must be read back first
    notes = [e for e in decision.events if isinstance(e, SteeringNoteEvent)]
    assert notes and "confirmation of: phone" in notes[-1].text

    folded = _apply(log, decision, pb)
    assert folded.slots["phone"].value == "555-0199"
    assert folded.slots["phone"].status == "provisional"

    # Read-back of the corrected value, caller says "yes": confirmed, advances.
    log.append(UtteranceEvent(role="assistant", text="So 555-0199, right?"))
    log.append(UtteranceEvent(role="user", text="yes"))
    state = ConversationState.fold(log, playbook=pb)
    decision = await Director(pb, CannedLLM({"advance": "intake.done"})).evaluate(state)
    assert _writes(decision)["phone"].status == "confirmed"
    assert _writes(decision)["phone"].value == "555-0199"
    adv = _advances(decision)
    assert adv and adv[0].to_checkpoint == "intake.done"


async def test_unanchored_reextraction_cannot_unseat_confirmed_slot() -> None:
    pb = Playbook.from_yaml(PER_SLOT_YAML)
    log = _confirmed_phone_log(pb, "Sam")
    state = ConversationState.fold(log, playbook=pb)
    llm = CannedLLM(
        {"slots": {"name": "Sam", "phone": "555-0199"}, "advance": "intake.done"}
    )
    decision = await Director(pb, llm).evaluate(state)
    assert _writes(decision)["phone"].correction is False
    folded = _apply(log, decision, pb)
    assert folded.slots["phone"].value == "555-0100"  # never-downgrade holds
    assert folded.slots["phone"].status == "confirmed"


def test_fold_correction_runs_invalidates() -> None:
    pb = Playbook.from_yaml(
        textwrap.dedent("""
        journeys:
          j:
            checkpoints:
              - id: c
                slots:
                  date: {type: str, gate: hard, invalidates: [slot_id]}
                  slot_id: {type: str}
              - id: done
                terminal: true
        """)
    )
    log = EventLog()
    log.append(AdvanceEvent(from_checkpoint=None, to_checkpoint="j.c", rule="init"))
    log.append(
        SlotWriteEvent(key="date", value="fri", status="confirmed", by="director")
    )
    log.append(SlotWriteEvent(key="slot_id", value="s1", status="confirmed", by="tool"))
    log.append(
        SlotWriteEvent(
            key="date",
            value="sat",
            status="provisional",
            by="director",
            correction=True,
        )
    )
    state = ConversationState.fold(log, playbook=pb)
    assert state.slots["date"].value == "sat"
    assert state.slots["date"].status == "provisional"
    assert "slot_id" not in state.slots
