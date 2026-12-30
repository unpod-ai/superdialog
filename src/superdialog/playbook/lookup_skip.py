"""When a caller turn needs no memory lookup: free rules, checked before searching.

Only a line with no question word is ever skipped. The word lists are in Hindi,
Hinglish and English. A question word that matches too much only costs a search.
"""

from __future__ import annotations

import re
from typing import Literal

from ..memory.protocol import MemoryQuery

SkipReason = Literal["grew", "everyday", "slot"]

#: Fewer words than this make a short answer, as the memory itself counts them.
_SHORT = 4
#: Words that ask for something. Devanagari stems match inside longer words.
_ASKS = re.compile(
    r"[?？]|क्या|कितन|कब|कहा[ँं]|कैस|क्यों|कौन|किस|बता|फीस|कीमत|प्राइस|चार्ज|खर्च|रेट"
    r"|\b(?:kya|kitn\w*|kab|kaha\w*|kais\w*|kyu\w*|kyon|kaun|kis\w*|bata\w*"
    r"|what|how|when|where|why|which|who|whom|whose|tell|price|fees?|cost|charges?"
    r"|rate)\b",
    re.IGNORECASE,
)
#: A whole line of these is an acknowledgement, a greeting or a plain yes or no.
_EVERYDAY = frozenset(
    """
    हाँ हां हा हाँजी जी अच्छा अच्छे ठीक है हैं ओके ओक हम्म हम हेलो हैलो हलो नमस्ते
    धन्यवाद शुक्रिया बस सही बिल्कुल बढ़िया ना नहीं नही
    haan han haa ha haanji ji accha achha acha achchha theek thik hai hmm hm
    nahi nahin na ok okay okk yes yeah yep yup no nope sure fine right alright
    thanks thank you hello hi hey bye
    """.split()  # noqa: SIM905 — words read better as words
)
_WORD_BREAKS = re.compile(r"[\s,.!।॥\"'…:;-]+")


def skip_reason(
    query: MemoryQuery, last: MemoryQuery | None, open_slot: bool
) -> SkipReason | None:
    """Why ``query`` needs no search, or ``None`` when it is searched.

    ``last`` is the last query that was searched; ``open_slot`` says the current
    step still lacks a required detail.

    * ``grew``: the caller kept talking, so the line starts with ``last``'s and no
      question was added. Its result is used again.
    * ``everyday``: every word is an everyday one, and the agent did not just make
      an offer (a question from a step with nothing left to collect).
    * ``slot``: a short answer to the agent's question about an open slot.
    """
    if last is not None and _grew(query, last):
        return None if _ASKS.search(query.text[len(last.text) :]) else "grew"
    if _ASKS.search(query.text):
        return None
    words = [w for w in _WORD_BREAKS.split(query.text.casefold()) if w]
    asked = query.agent_reply.rstrip().endswith(("?", "？"))
    if words and all(w in _EVERYDAY for w in words):
        return None if asked and not open_slot else "everyday"
    if open_slot and asked and len(words) < _SHORT:
        return "slot"
    return None


def _grew(query: MemoryQuery, last: MemoryQuery) -> bool:
    """``query`` continues ``last``, with no reply from the agent between them."""
    return (
        bool(last.text)
        and query.text.startswith(last.text)
        and (query.previous, query.agent_reply) == (last.previous, last.agent_reply)
    )
