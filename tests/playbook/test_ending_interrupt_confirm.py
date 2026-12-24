"""A call-ending interrupt is confirmed before it ends the call.

The shared verdict call fired call-ending interrupts on ordinary lines in live
QA: "Hindi nahi aati" on a plain Hindi question, "not interested" mid-pitch.
Each routed straight to a terminal step and the agent hung up. The goodbye
interrupt already had a dedicated yes/no check; every other LLM-judged
interrupt whose target ENDS the call now gets the same check on its own
``when`` before it is honored. A failed or unclear check keeps the call going.
"""

import json

from superdialog.playbook.director import Director
from superdialog.playbook.events import AdvanceEvent, EventLog, UtteranceEvent
from superdialog.playbook.models import Playbook
from superdialog.playbook.state import ConversationState

_YAML = """
persona: "You are a telecaller."
journeys:
  main:
    checkpoints:
      - id: pitch
        goal: "Explain the offer"
        guidance: "Explain the offer."
        advance_when:
          - {when: "caller understood", judge: llm, to: main.visit}
      - id: visit
        goal: "Book a visit"
        guidance: "Ask for a day."
      - id: refuse_end
        terminal: true
        outcome: not_interested
        say_verbatim: "Theek hai, dhanyavaad."
      - id: busy_ask
        goal: "Ask for a callback time"
        guidance: "Ask when to call back."
interrupts:
  - {id: dnc, when: "caller explicitly says never call him again",
     judge: llm, to: main.refuse_end}
  - {id: busy, when: "caller says he is busy right now",
     judge: llm, to: main.busy_ask}
"""


class _LLM:
    """Shared verdict claims ``interrupt``; the confirm check answers ``confirm``."""

    def __init__(self, interrupt: str, confirm: object) -> None:
        self.interrupt = interrupt
        self.confirm = confirm
        self.confirm_prompts: list[str] = []

    async def complete(self, messages, **kwargs) -> str:
        system = messages[0].get("content", "")
        if "strict binary classifier" in system:
            self.confirm_prompts.append(system)
            if isinstance(self.confirm, Exception):
                raise self.confirm
            return json.dumps({"match": self.confirm})
        return json.dumps(
            {"slots": {}, "advance": None, "note": None, "interrupt": self.interrupt}
        )


def _state(user_text: str) -> tuple[Playbook, ConversationState]:
    pb = Playbook.from_yaml(_YAML)
    log = EventLog()
    log.append(
        AdvanceEvent(from_checkpoint=None, to_checkpoint="main.pitch", rule="init")
    )
    log.append(UtteranceEvent(role="user", text=user_text))
    return pb, ConversationState.fold(log, playbook=pb)


def _advances(decision) -> list[str]:
    return [e.rule for e in decision.events if isinstance(e, AdvanceEvent)]


async def test_unconfirmed_call_ending_interrupt_keeps_the_call_going() -> None:
    pb, state = _state("अच्छा, क्या आप मेरा लाइसेंस और कुछ जानकारी दे सकते हैं?")
    llm = _LLM("dnc", confirm=False)
    decision = await Director(pb, llm).evaluate(state)
    assert "interrupt:dnc" not in _advances(decision)
    # The check is asked about THIS interrupt's own condition.
    assert llm.confirm_prompts
    assert "never call him again" in llm.confirm_prompts[0]


async def test_confirmed_call_ending_interrupt_is_honored() -> None:
    pb, state = _state("Mujhe dobara call mat karna, kabhi nahi.")
    decision = await Director(pb, _LLM("dnc", confirm=True)).evaluate(state)
    assert "interrupt:dnc" in _advances(decision)


async def test_a_failed_check_never_ends_the_call() -> None:
    pb, state = _state("Mujhe dobara call mat karna.")
    llm = _LLM("dnc", confirm=RuntimeError("llm down"))
    decision = await Director(pb, llm).evaluate(state)
    assert "interrupt:dnc" not in _advances(decision)


async def test_interrupt_that_does_not_end_the_call_is_not_rechecked() -> None:
    pb, state = _state("Abhi busy hoon.")
    llm = _LLM("busy", confirm=False)
    decision = await Director(pb, llm).evaluate(state)
    assert "interrupt:busy" in _advances(decision)
    assert llm.confirm_prompts == []
