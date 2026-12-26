"""When a step waits because a tool it runs still lacks details.

Pure functions of (playbook, state), shared by the runtime (runs nothing), the
Director (what a "yes" confirms) and the Talker (what to ask, and that the
step's success line is not true yet). The live steering note cannot carry this:
supervisor, repair and budget notes all overwrite it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Checkpoint, Playbook, SlotSpec, ToolSpec
from .state import ConversationState, _ekey, cancels, sent_key
from .toolexec import details_of, skips

#: Prefix of every note that holds a tool back.
DENY_PREFIX = "Do not perform or promise"
#: Why an irreversible tool with settled details is still not sent.
NOT_AGREED = "the caller has not agreed to it"

#: The whole turn agrees and says nothing else. Wider than the Director's
#: routing regex (on a held step this is the only way to say yes), but it can
#: send something irreversible: no questions ("right?"), no "it's fine".
_YES = (
    r"yes|yeah|yep|yup|sure|ok(?:ay)?|please|proceed|go ahead|"
    r"(?:do|book) (?:it|that)|"
    r"correct|right|exactly|perfect|absolutely|definitely|(?:i )?confirm(?:ed)?|"
    r"(?:that|it)(?:['’]s| is) (?:right|correct)|"
    r"ha+nji|ha+n|haa+|jee|ji|theek(?: hai)?|thik(?: hai)?|sahi(?: hai)?|bilkul|"
    r"(?:book )?kar (?:do|dijiye|dijie)|"
    r"हाँजी|हांजी|हाँ|हां|जी|ठीक(?: है)?|सही(?: है)?|बिल्कुल|बिलकुल|"
    r"(?:बुक )?कर (?:दो|दीजिए|दीजिये)"
)
#: No yes on its own. Must not overlap _YES (backtracking), nor end on "and".
_FILLER = (
    r"it is(?! (?:right|correct))|and(?=[\s,]+(?!u+m|u+h)\w)|"
    r"u+m+|u+h+|acc?ha|अच्छा|thanks|thank you|sir|ma['’]?am|madam|"
    r"for me|then"
)
_GAP = r"(?:[\s,.!:।-]+|$)"
_AGREES_RE = re.compile(
    rf"(?:(?:{_FILLER}){_GAP})*(?:{_YES}){_GAP}(?:(?:{_YES}|{_FILLER}){_GAP})*",
    re.IGNORECASE,
)


#: A turn that opens with a yes and goes on ("yes, that's right, the 5th").
_OPENS_YES_RE = re.compile(
    rf"(?:(?:{_FILLER}){_GAP})*(?:{_YES}|sounds (?:good|great|fine)|that works|"
    rf"great|good|fine|all ?right|of course){_GAP}",
    re.IGNORECASE,
)
#: What may turn such a yes into something else.
_BUT_RE = re.compile(
    r"\?|n['’]t\b|\b(?:no|not|nope|never|but|wait|hold|stop|actually|instead|rather|"
    r"change|later|(?<!the )first(?! of (?!all))|before|after|until|if|unless|except|maybe|"
    r"perhaps|cancel|wrong|incorrect|hang on|let me|"
    r"leave it|what|when(?:ever)?|which|who|how|why|where|can you|could you|"
    r"nahi+n?|galat|mat|lekin|magar|par|ruk\w*|pehle|baad|agar|kya|kab|kaun|kitn\w*)\b|"
    r"नहीं|गलत|मत|लेकिन|मगर|पर |रुक|पहले|बाद|अगर|क्या|कब|कौन|कितन",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Hold:
    """The tools a step cannot run yet, and what they still need."""

    tool: ToolSpec
    missing: list[str]  # storage keys without a value
    unconfirmed: list[str]  # storage keys the caller has not agreed to
    askable: bool  # the caller can settle all of it on this step
    taken_back: bool = False  # they had agreed: ask again, even if strict
    permission: bool = False  # only the caller's go-ahead is missing
    also: tuple[ToolSpec, ...] = ()  # the go-ahead is for these too

    @property
    def needs(self) -> str:
        if self.permission:
            return NOT_AGREED
        needs = needs_text(self.missing, self.unconfirmed)
        return needs or "still need the caller's yes"

    @property
    def note(self) -> str:
        """What the Talker is told while the step waits."""
        if not self.askable:
            return (
                f"{DENY_PREFIX} '{self.tool.id}' — it has not been done and "
                "cannot be done now. Say so if asked; do not ask the caller "
                "for anything to complete it."
            )
        text = deny_text(self.tool, self.needs, *self.also)
        if self.tool.tier != "irreversible" or self.missing:
            return text
        return (
            f"{text} Read them back in one line and end it with a question that "
            f"asks for permission to do {'all of it' if self.also else 'it'}, "
            'such as "Shall I book it?".'
        )


def agrees(text: str) -> bool:
    """True when the caller's whole turn is a yes."""
    return _AGREES_RE.fullmatch(text.strip()) is not None


def opens_with_yes(text: str) -> bool:
    """True for a yes that goes on without a "but". Good enough to settle a detail
    of an ``irreversible`` tool: a model still judges the go-ahead itself."""
    text = text.strip()
    return agrees(text) or bool(_OPENS_YES_RE.match(text) and not _BUT_RE.search(text))


def deny_text(tool: ToolSpec, reason: str, *also: ToolSpec) -> str:
    names = ", ".join(f"'{t.id}'" for t in (tool, *also))
    return (
        f"{DENY_PREFIX} {names} yet — {reason}. "
        "Confirm the details with the caller first."
    )


NOT_DONE = "was NOT done"
#: Why a tool waits while the Talker is told to put something right.
CORRECTING = "a correction is in flight"


def not_done_text(tools: list[ToolSpec]) -> str:
    names = ", ".join(f"'{t.id}'" for t in tools)
    return f"{names} {NOT_DONE}. Never say or imply that it was."


def needs_text(missing: list[str], unconfirmed: list[str]) -> str:
    """What still blocks a move (the Director's advance steer parses it too)."""
    parts = []
    if missing:
        parts.append(f"still need: {', '.join(missing)}")
    if unconfirmed:
        parts.append(f"still need confirmation of: {', '.join(unconfirmed)}")
    return "; ".join(parts)


def awaits_yes(pb: Playbook, tool: ToolSpec, state: ConversationState) -> bool:
    """The caller took their agreement back, or cancelled what they agreed to: no
    step runs a tool with ``requires`` before the next yes. A goodbye step cannot
    ask, so what was said before it does not count there."""
    since = state.checkpoint_entered_version if caller_left(pb, state) else 0
    if state.freed_tools.get(tool.id, 0) > since:
        return True
    return state.taken_back > since and tool.id not in state.agreed_tools


def was_sent(tool: ToolSpec, state: ConversationState) -> bool:
    """An irreversible tool that already went out with these details: to run it
    again only returns that result."""
    details = details_of(tool, state)
    return details is not None and sent_key(tool.id, details) in state.sent


def unsettled(pb: Playbook, tool: ToolSpec, state: ConversationState) -> list[str]:
    """``tool.requires`` keys that keep a step from running it."""
    return [] if was_sent(tool, state) else _unsettled(pb, tool, state)


def _unsettled(pb: Playbook, tool: ToolSpec, state: ConversationState) -> list[str]:
    if awaits_yes(pb, tool, state):
        return list(tool.requires)
    return unmet_requires(pb, tool, state)


def unmet_requires(pb: Playbook, tool: ToolSpec, state: ConversationState) -> list[str]:
    """``tool.requires`` keys whose value is missing or not confirmed."""
    unmet = []
    for key in tool.requires:
        slot = state.slots.get(key)
        if slot is None or slot.value is None:
            unmet.append(key)
        elif slot.status != "confirmed" and _must_confirm(pb, tool, key):
            unmet.append(key)
    return unmet


def caller_left(pb: Playbook, state: ConversationState) -> bool:
    """The current step was entered on a goodbye or a silent line: asking for
    details now would keep a finished call open.

    An interrupt to a step that goes on must say so in its id: ``when`` texts
    also mention goodbyes to exclude them.
    """
    if state.entered_rule == "policy:silence":
        return True
    return any(
        i.is_goodbye
        and not i.resume
        and ("bye" in i.id.lower() or pb.checkpoint(i.to).terminal)
        for i in pb.interrupts
        if state.entered_rule == f"interrupt:{i.id}"
    )


def unsent_tools(pb: Playbook, state: ConversationState) -> list[ToolSpec]:
    """Tools with ``requires`` that the current step has yet to run."""
    return [t for t in _to_run(pb, state) if t.requires]


def tool_waits(pb: Playbook, state: ConversationState) -> bool:
    """The current step has a tool that was refused or lacks a detail: it is
    tried again before the step's rules get their turn. Only tiered tools can be."""
    return any(t.tier not in (None, "reversible") for t in _to_run(pb, state))


def repeats_effect(tools: list[ToolSpec]) -> bool:
    """To run ``tools`` again does something again that nothing keeps from being
    repeated, such as a charge."""
    return any(t.effective_tier != "reversible" and not t.requires for t in tools)


def _pipeline_failed(state: ConversationState) -> bool:
    result = state.tool_results.get("pipeline")
    return (
        result is not None
        and result.version > state.checkpoint_entered_version
        and not result.ok
    )


def went_through(tool: ToolSpec, state: ConversationState) -> bool:
    """``tool`` was done with the current details, perhaps by another run."""
    details = details_of(tool, state)
    sent = state.sent.get(sent_key(tool.id, details)) if details is not None else None
    return sent is not None and sent.ok


def failed_tools(pb: Playbook, state: ConversationState) -> list[ToolSpec]:
    """Irreversible tools that did not go through on this visit, or may not
    have. In a failed pipeline that includes those it never got to."""
    if state.checkpoint_id is None:
        return []
    cp = pb.checkpoint(state.checkpoint_id)
    return [
        t
        for t in pb.step_tools(cp)
        if t.tier == "irreversible"
        and (
            t.id in state.tools_called and t.id in state.failed_tools
            if t.id in cp.on_enter
            else _pipeline_failed(state)
            and (t.id not in state.tools_called or t.id in state.failed_tools)
        )
        and not went_through(t, state)
    ]


def undone_tools(pb: Playbook, state: ConversationState) -> list[ToolSpec]:
    """Irreversible tools the current step cannot say it has done, so the step
    after it does not hold."""
    unsent = [
        t
        for t in unsent_tools(pb, state)
        if t.tier == "irreversible" and not went_through(t, state)
    ]
    return unsent + failed_tools(pb, state)


def script_untrue(pb: Playbook, state: ConversationState) -> bool:
    """The step's scripted line announces something that has not happened."""
    if state.checkpoint_id is None:
        return False
    tools = pb.step_tools(pb.checkpoint(state.checkpoint_id))
    if unsent_tools(pb, state) or failed_tools(pb, state):
        return True
    if _pipeline_failed(state) and any(t.requires for t in tools):
        return True
    cancelling = set(cancels(pb).values())
    anew = {t.compensate for t in tools if t.id in state.visit}
    for tool in tools:  # done on this visit, but cancelled, changed or in doubt since
        done = state.visit.get(tool.id)
        if done is None:
            continue
        now = state.sent.get(sent_key(tool.id, details_of(tool, state) or {}))
        if now is not None and now.ok:
            continue  # what they want now is booked, whichever run did it
        booked = state.sent.get(done.key)
        if booked is None and not done.moved and tool.id not in anew:
            return True  # (a cancellation is forgotten once it is booked anew)
        if booked is not None and not booked.ok:
            return True
        if tool.id in cancelling:
            continue  # it stands, whatever they ask for next
        if sent_key(tool.id, done.details) != done.key:
            return True
    return False


def _stays_skipped(
    tool: ToolSpec, earlier: list[ToolSpec], state: ConversationState
) -> bool:
    """``tool`` is skipped now, and no tool that runs before it can change that."""
    when = tool.when or ""
    if not skips(tool, state):
        return False
    read = ["results.", "env."] if earlier else []
    return not any(
        k in when for k in (*read, *(k for t in earlier for k in t.slot_updates))
    )


def permission_due(
    pb: Playbook, tools: list[ToolSpec], state: ConversationState
) -> list[ToolSpec]:
    """Those of ``tools``, run in this order, that would send an irreversible
    request for settled details."""
    fresh = _fresh(tools, state)
    return [
        t
        for i, t in enumerate(tools)
        if t.tier == "irreversible"
        and t in fresh
        and not (t.run_once and state.tool_call_counts.get(t.id, 0) > 0)
        and not unmet_requires(pb, t, state)
        and not _stays_skipped(t, tools[:i], state)
    ]


def unpermitted(pb: Playbook, state: ConversationState) -> list[ToolSpec]:
    """Irreversible tools of the current step that are ready to be sent, but the
    caller has not agreed to with these details."""
    given = state.permission
    return [
        t
        for t in permission_due(pb, _to_run(pb, state), state)
        if given is None
        or t.id not in given.tools
        or not (details_of(t, state) or {}).items() <= given.details.items()
    ]


def find_hold(pb: Playbook, state: ConversationState) -> Hold | None:
    """Why the current step waits, or None.

    The step is judged as a whole, before its first side effect: while any tool
    it has yet to run is short of a detail, none of them runs.
    """
    if state.checkpoint_id is None:
        return None
    cp = pb.checkpoint(state.checkpoint_id)
    due = to_do(pb, state)
    guarded = [t for t in due if t.requires]
    taken_back = any(awaits_yes(pb, t, state) for t in guarded)
    needs: dict[str, ToolSpec] = {}
    coming: set[str] = set()  # set by an on_enter tool that runs earlier
    for tool in due:
        for key in _unsettled(pb, tool, state):
            if key not in coming:
                needs.setdefault(key, tool)
        if tool.id in cp.on_enter:
            coming |= tool.slot_updates.keys()
    for tool in _to_run(pb, state):  # one already sent waits for these as well
        for key in _own_unconfirmed(pb, tool, state):
            if key not in coming:
                needs.setdefault(key, tool)
    if not needs and not taken_back:
        # Asked for once the check has said no, not before it ran.
        refused = unpermitted(pb, state) if state.permission_refused else []
        if not refused:
            return None
        askable = not caller_left(pb, state)
        first, *also = refused
        return Hold(first, [], [], askable, permission=True, also=tuple(also))
    filled = [k for k in needs if (s := state.slots.get(k)) and s.value is not None]
    return Hold(
        tool=next(iter(needs.values()), None) or guarded[0],
        missing=[k for k in needs if k not in filled],
        unconfirmed=filled,
        askable=not caller_left(pb, state)
        and all(
            # "Shall I still?" can be asked about a looked-up id too.
            taken_back and k in filled or _askable(pb, cp, k, k in filled)
            for k in needs
        ),
        taken_back=taken_back,
    )


def _own_unconfirmed(
    pb: Playbook, tool: ToolSpec, state: ConversationState
) -> list[str]:
    """Required details of the current step that ``tool`` does not ask for, but
    which have to be confirmed before it runs, and are not yet."""
    if tool.tier in (None, "reversible") or not tool.requires:
        return []
    if state.checkpoint_id is None:
        return []
    cp = pb.checkpoint(state.checkpoint_id)
    return [
        key
        for bare, spec in cp.slots.items()
        if spec.required
        and not spec.authoritative
        # else it only has to be filled: also when it is another tool's detail
        and (
            pb.slot_gate(bare, cp) == "hard"
            or tool.tier == "irreversible"
            and not pb.read_back(bare, cp)
        )
        and (slot := state.slots.get(key := _ekey(cp.entity, bare))) is not None
        and slot.value is not None
        and slot.status != "confirmed"
    ]


def with_tool_slots(pb: Playbook, cp: Checkpoint) -> Checkpoint:
    """``cp`` plus the slots its tools ``require``, so a step that is held back
    on a detail can also take it (or a correction) from the caller. Unless the
    author gated the slot, it is as strict here as the tool needs it to be.
    """
    extra: dict[str, SlotSpec] = {}
    for tool in pb.step_tools(cp):
        for key in tool.requires:
            bare = key.rpartition(":")[2]
            spec = cp.slots.get(bare) or pb.slot_spec(bare, cp.entity)
            if spec is None or _ekey(cp.entity, bare) != key:
                continue
            if spec.gate is None and _must_confirm(pb, tool, key):
                spec = spec.model_copy(update={"gate": "hard"})
            if bare not in extra or spec.gate == "hard":
                extra[bare] = spec
    if not extra:
        return cp
    return cp.model_copy(update={"slots": {**cp.slots, **extra}})


def to_do(pb: Playbook, state: ConversationState) -> list[ToolSpec]:
    """Without the requests already sent. They still make the step ask when it
    would repeat something else, or cancels them first and so sends them again."""
    return _fresh(_to_run(pb, state), state)


def _fresh(tools: list[ToolSpec], state: ConversationState) -> list[ToolSpec]:
    if repeats_effect(tools):
        return tools
    ids = [t.id for t in tools]
    return [
        t
        for i, t in enumerate(tools)
        if not was_sent(t, state) or t.compensate in ids[:i]
    ]


def _to_run(pb: Playbook, state: ConversationState) -> list[ToolSpec]:
    if state.checkpoint_id is None:
        return []
    cp = pb.checkpoint(state.checkpoint_id)
    result = state.tool_results.get("pipeline")
    pipeline_ran = (
        result is not None and result.version > state.checkpoint_entered_version
    )
    return [
        tool
        for tool in pb.step_tools(cp)
        if (
            tool.id not in state.tools_called and not skips(tool, state)
            if tool.id in cp.on_enter
            else not pipeline_ran
        )
    ]


def _must_confirm(pb: Playbook, tool: ToolSpec, key: str) -> bool:
    """Irreversible: always. Otherwise when a step that collects it gates hard."""
    if tool.tier == "irreversible":
        return True
    bare = key.rpartition(":")[2]
    return any(
        pb.slot_gate(bare, cp) == "hard"
        for journey in pb.journeys.values()
        for cp in journey.checkpoints
        if bare in cp.slots and _ekey(cp.entity, bare) == key
    )


def _askable(pb: Playbook, cp: Checkpoint, key: str, filled: bool) -> bool:
    """A value can be agreed to on any step; a missing one can only be given on
    a step of the same entity, and one picked from a look-up only where the
    look-up runs (elsewhere its list may be for the old day).

    ponytail: in a multi_entity playbook a missing detail of someone else is
    not collected here; guard the advance rule that leads here as well.
    """
    bare = key.rpartition(":")[2]
    spec = cp.slots.get(bare) or pb.slot_spec(bare)
    if spec is None or spec.authoritative:
        return False
    if filled:
        return True
    if (source := spec.resolve_from) is not None and not any(
        source.result == (t.store_response_as or t.id) for t in pb.step_tools(cp)
    ):
        return False
    return _ekey(cp.entity, bare) == key
