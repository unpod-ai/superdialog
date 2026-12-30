"""Which caller lines skip the memory lookup, by the free rules."""

from __future__ import annotations

import pytest

from superdialog.memory import MemoryQuery
from superdialog.playbook.lookup_skip import SkipReason, skip_reason

OFFER = "Shall I tell you the fees?"
ASK_TIME = "What time suits you?"
NOTED = "Noted, thank you."


@pytest.mark.parametrize(
    ("text", "agent", "open_slot", "reason"),
    [
        ("हाँ", OFFER, False, None),  # yes to an offer: look it up
        ("हाँ जी", "आपका नाम आशा है, सही?", True, "everyday"),  # confirms a read-back
        ("ok", NOTED, False, "everyday"),
        ("अच्छा।", NOTED, True, "everyday"),
        ("Theek hai.", ASK_TIME, True, "everyday"),
        ("8 बजे", ASK_TIME, True, "slot"),
        ("Asha", "May I have your name?", True, "slot"),
        ("8 बजे", ASK_TIME, False, None),  # nothing left to collect
        ("8 बजे", NOTED, True, None),  # nothing was asked
        ("fees kitni hai", ASK_TIME, True, None),
        ("हाँ, फीस क्या है?", OFFER, True, None),
        ("what about parking", ASK_TIME, True, None),
        ("ok?", NOTED, False, None),
        ("मैं दो लोगों के साथ आऊँगा", ASK_TIME, True, None),  # four words or more
        ("", NOTED, False, None),
    ],
)
def test_which_lines_are_looked_up(
    text: str, agent: str, open_slot: bool, reason: SkipReason | None
) -> None:
    query = MemoryQuery("turn", text, "", agent)
    assert skip_reason(query, None, open_slot) == reason


SEARCHED = MemoryQuery("turn", "हाँ, मैं अकेले आऊँगा", "", "हम मदद करेंगे।")


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("हाँ, मैं अकेले आऊँगा। 2 लोग आएँगे", "grew"),
        ("हाँ, मैं अकेले आऊँगा", "grew"),  # the same line again
        ("हाँ, मैं अकेले आऊँगा। Package Price?", None),  # a question was added
    ],
)
def test_a_turn_that_grew_uses_its_lookup_again(
    text: str, reason: SkipReason | None
) -> None:
    query = MemoryQuery("turn", text, SEARCHED.previous, SEARCHED.agent_reply)
    assert skip_reason(query, SEARCHED, open_slot=False) == reason


def test_a_line_after_another_reply_is_a_new_turn() -> None:
    query = MemoryQuery("turn", SEARCHED.text + " और", SEARCHED.text, "ठीक है।")
    assert skip_reason(query, SEARCHED, open_slot=False) is None


def test_an_empty_line_searched_before_grows_nothing() -> None:
    query = MemoryQuery("turn", "ok", "", "")
    assert skip_reason(query, MemoryQuery("turn"), open_slot=False) == "everyday"
