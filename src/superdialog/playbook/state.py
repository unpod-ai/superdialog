"""ConversationState: a pure fold over the event log (design doc §3)."""

from __future__ import annotations

import copy
import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ._canon import canonical_json
from .events import (
    AdvanceEvent,
    AgreementEvent,
    EnvWriteEvent,
    Event,
    EventLog,
    ExternalEvent,
    PermissionEvent,
    Request,
    RevertEvent,
    ScratchpadEvent,
    SessionEndEvent,
    SessionStartEvent,
    SlotWriteEvent,
    SpeechCorrectionEvent,
    SteeringNoteEvent,
    SummaryEvent,
    ToolCallEvent,
    ToolResultEvent,
    UtteranceEvent,
)
from .models import Playbook, SlotSpec, ToolSpec

#: A resume-stack entry older than this many subsequent advances is stale:
#: "resuming" to it would teleport the caller minutes backward. Reaped by the
#: fold (pure — no event needed; the non-resume is visible in traversals).
_RESUME_STACK_MAX_AGE = 6


def _superseded_versions(log: EventLog) -> set[int]:
    """Versions whose STATE effects were rewound by an active ``RevertEvent``.

    Walked newest-first so a later revert that covers an earlier revert's own
    version deactivates it — the earlier revert's range then re-applies, which
    is exactly "state as of the later revert's target".
    """
    dead: set[int] = set()
    for e in reversed(log.events):
        if isinstance(e, RevertEvent) and e.version not in dead:
            dead.update(range(e.superseded_from, e.superseded_to + 1))
    return dead


def _ekey(entity: str, key: str) -> str:
    """Composite storage key. 'caller' keeps the BARE key so single-entity
    playbooks (multi_entity off, entity defaults 'caller') store exactly as
    today — backward compatible. Other entities namespace: 'partner:dob'."""
    return key if entity == "caller" else f"{entity}:{key}"


def sent_key(tool: str, details: dict[str, Any]) -> str:
    """Identifies a request by what was agreed to. Text is compared loosely: a
    detail heard again as "asha" is not a second booking."""
    return canonical_json([tool, {k: _same(v) for k, v in details.items()}])


def _same(value: Any) -> Any:
    return value.strip().casefold() if isinstance(value, str) else value


class SlotValue(BaseModel):
    """A slot's current value plus its provenance and confirmation status."""

    value: Any
    status: Literal["provisional", "confirmed"]
    by: str
    version: int
    entity: str = "caller"  # whose slot; "caller" stays backward compatible


class ToolResult(BaseModel):
    """Stored outcome of a tool call, keyed by its `store_as` name."""

    tool: str
    ok: bool
    status: int | None = None
    data: Any = None
    error: str | None = None
    unknown: bool = False
    details: dict[str, Any] | None = None  # of an entry in ``sent``
    version: int


class Done(Request):
    """A request that was, or may have been, done."""

    tool: str
    sure: bool  # done, not only maybe
    undid: str = ""  # a cancellation: the ``key`` of the booking it undid
    stands: bool = True  # not undone since


class Visit(BaseModel):
    """The last request of a tool that succeeded, or was reused, on this visit."""

    key: str  # its ``sent_key``; "" when it was not about the current details
    # The current details, without what a tool changed since: that is still about
    # the same request, a caller's change is not.
    details: dict[str, Any]
    moved: bool = False  # the step's own run then cancelled a booking like it


def tied(playbook: Playbook) -> dict[str, list[str]]:
    """Each tool that can be cancelled, or cancels one -> the booking's details."""
    out: dict[str, list[str]] = {}
    for tool in playbook.tools:
        for t in (tool.id, tool.compensate) if tool.compensate else ():
            out.setdefault(t, []).extend(tool.requires)
    return out


def cancels(playbook: Playbook | None) -> dict[str, str]:
    """Tool -> the tool that cancels it."""
    tools = playbook.tools if playbook else ()
    return {tool.id: tool.compensate for tool in tools if tool.compensate}


def matching(
    sent: dict[str, ToolResult],
    slots: dict[str, SlotValue],
    booking: ToolSpec | None = None,
) -> list[str]:
    """The keys of ``sent`` whose details are the ones in ``slots``. Of an earlier
    cancellation of ``booking``, only the details they share have to be."""
    keys = []
    for key, r in sent.items():
        own = booking is not None and r.tool == booking.compensate
        now = {
            d: value
            if own and booking and d not in booking.requires
            else (slots[d].value if d in slots else None)
            for d, value in (r.details or {}).items()
        }
        if sent_key(r.tool, now) == key:
            keys.append(key)
    return keys


def track_sent(
    sent: dict[str, ToolResult],
    calls: dict[str, ToolCallEvent],
    e: Event,
    cancelled_by: dict[str, str],
    slots: dict[str, SlotValue],
) -> set[str]:
    """Keep ``sent``, the requests that must not go out again, up to date with
    ``e``. ``calls`` holds those without a result yet. Returns the tools whose
    request with the current details was cancelled."""
    freed: set[str] = set()
    if isinstance(e, ToolCallEvent):
        calls[e.tool] = e
    if not isinstance(e, ToolResultEvent) or e.reused:
        return freed
    call = calls.pop(e.tool, None)
    details = call.details if call else None
    if details is not None and (e.ok or e.unknown):
        result = _tool_result(e).model_copy(update={"details": details})
        key = sent_key(e.tool, details)
        sent.pop(key, None)  # so that the latest comes last
        sent[key] = result
    # Without a clear answer it may have been done. Then a booking is in doubt
    # after its cancellation, and may be cancelled again after a new booking.
    unclear = e.unknown or (not e.ok and (e.status is None or e.status >= 500))
    others = undone = {t for t, by in cancelled_by.items() if by == e.tool}
    if e.ok or e.unknown or (unclear and details is None):
        others = undone | {cancelled_by.get(e.tool)}
    now = matching(sent, slots)
    # Which one it was about was settled when it left, not when it is logged.
    about = now if call is None or call.matches is None else call.matches
    for other in others if e.ok or unclear else ():
        # Only the one it was about: other bookings still stand.
        keys = [k for k, r in sent.items() if r.tool == other]
        named = any(json.loads(k)[0] == other for k in about)  # maybe gone by now
        latest = keys[-1:] if other in undone and not named else []
        for k in [k for k in keys if k in about] or latest:
            if unclear and other in undone:
                doubt = {"ok": False, "unknown": True}
                sent[k] = sent[k].model_copy(update=doubt)
                continue
            del sent[k]
            if k in now and other in undone:
                freed.add(other)
    return freed


def track_request(
    requests: dict[str, Done],
    calls: dict[str, ToolCallEvent],
    e: Event,
    cancelled_by: dict[str, str],
) -> None:
    """Count in ``requests`` how often the request that ``e`` answers was undone.

    One cancellation undoes one booking: a clear one with the same details, else
    one in doubt with them, else the latest clear one. The same cancellation once
    more undoes nothing, nor does one without a clear answer."""
    call = calls.get(e.tool) if isinstance(e, ToolResultEvent) else None
    if not isinstance(e, ToolResultEvent) or call is None or call.request is None:
        return
    if e.reused or (not e.ok and not e.unknown and 0 < (e.status or 0) < 500):
        return
    req, was = call.request, requests.get(call.request.key)
    if was is not None and was.stands and was.sure and was.n == req.n:
        requests[req.key] = requests.pop(req.key)  # so that the latest comes last
        return
    requests.pop(req.key, None)
    done = Done(**req.model_dump(), tool=e.tool, sure=e.ok)
    booked = {t for t, by in cancelled_by.items() if by == e.tool}
    if not booked:
        for r in requests.values():
            if r.undid == req.key and r.stands:  # may be cancelled once more
                r.stands, r.n = False, r.n + 1
    elif e.ok:
        there = [r for r in requests.values() if r.tool in booked and r.stands]
        same = [
            r
            for r in there
            if sent_key("", r.about)
            == sent_key("", {d: req.about.get(d) for d in r.about})
        ]
        clear = [r for r in there if r.sure]
        for r in ([r for r in same if r.sure] or same or clear)[-1:]:
            r.stands, r.n, done.undid = False, r.n + 1, r.key
    requests[req.key] = done


def _tool_result(e: ToolResultEvent) -> ToolResult:
    return ToolResult(
        tool=e.tool,
        ok=e.ok,
        status=e.status,
        data=copy.deepcopy(e.data),
        error=e.error,
        unknown=e.unknown,
        version=e.version,
    )


class TranscriptEntry(BaseModel):
    """One utterance in the conversation transcript."""

    role: str
    text: str
    version: int


def _heard_question(line: str, cut: SpeechCorrectionEvent) -> bool:
    """The caller heard ``line`` up to its last question (else to its end).

    Counted in words, so answering over the last syllable still counts.
    """
    question = line[: line.rfind("?") + 1] or line
    heard = cut.heard_text.removesuffix("[interrupted by caller]")
    return cut.prefix_known and len(heard.split()) >= len(question.split())


class ConversationState(BaseModel):
    """Derived snapshot of a conversation, computed by folding the event log."""

    version: int = 0
    now: datetime | None = None  # per-call anchor from SessionStartEvent
    checkpoint_id: str | None = None
    checkpoint_entered_version: int = 0  # version of the AdvanceEvent that entered it
    # Append-only audit trail of exited checkpoints (revisits duplicate).
    completed: list[str] = Field(default_factory=list)
    # Checkpoints to return to after a resume=True interrupt detour finishes
    # (LIFO). Pushed with the step we left when such an interrupt fires; popped
    # by the synthesized "resume" advance. Derived purely from the log.
    resume_stack: list[str] = Field(default_factory=list)
    # Advance ordinal at push, parallel to resume_stack (same length, same
    # order); entries whose ordinal falls >_RESUME_STACK_MAX_AGE advances
    # behind are expired by the fold.
    resume_stack_seq: list[int] = Field(default_factory=list)
    # True when the CURRENT checkpoint was entered by a resume=True interrupt —
    # the runtime uses this to know it should return once the detour is done.
    entered_via_resume: bool = False
    transcript: list[TranscriptEntry] = Field(default_factory=list)
    slots: dict[str, SlotValue] = Field(default_factory=dict)
    # Version at which the caller last took their agreement back; 0: it stands.
    taken_back: int = 0
    agreed_tools: set[str] = Field(default_factory=set)  # agreed to again since
    # Tool -> version at which its request was cancelled: the "yes" was to that
    # one, so a step asks before it sends it again.
    freed_tools: dict[str, int] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    tool_results: dict[str, ToolResult] = Field(default_factory=dict)
    # tools whose last request failed -> its HTTP status, if any
    # By tool id: the last result of each tool that stores none.
    unstored_results: dict[str, ToolResult] = Field(default_factory=dict)
    failed_tools: dict[str, int | None] = Field(default_factory=dict)
    unsure_tools: set[str] = Field(default_factory=set)  # last result is unknown
    # Irreversible requests that were, or may have been, carried out, by
    # ``sent_key``. Kept across a rewind: that does not un-send them.
    sent: dict[str, ToolResult] = Field(default_factory=dict)
    # By ``Request.key``, for the Idempotency-Key; also kept.
    requests: dict[str, Done] = Field(default_factory=dict)
    called_at: dict[str, int] = Field(default_factory=dict)  # tool -> last request
    # The caller's answer to the irreversible tools of this step: the tools and
    # details agreed to; else whether that was refused, and how often.
    permission: PermissionEvent | None = None
    permission_refused: bool = False
    refusals: int = 0
    tools_called: set[str] = Field(default_factory=set)  # since checkpoint entry
    visit: dict[str, Visit] = Field(default_factory=dict)  # tool -> its request
    tool_call_counts: dict[str, int] = Field(default_factory=dict)
    scratchpad: list[str] = Field(default_factory=list)
    steering_note: str | None = None
    steering_kind: str = "steer"
    steering_version: int = 0
    entered_rule: str = ""  # the advance rule that led to this checkpoint
    # State version behind the last assistant line; 0 for canned prompts.
    spoke_from_version: int = 0
    summary: str = ""
    silence_count: int = 0  # silences since checkpoint entry (reset on advance)
    ended: bool = False
    outcome: str | None = None
    user_turns_in_checkpoint: int = 0
    language: str | None = None  # sticky reply language; adheres to the bridge

    @classmethod
    def fold(
        cls, log: EventLog, playbook: Playbook | None = None
    ) -> "ConversationState":
        """Fold the event log into a fresh state snapshot.

        Returns a snapshot whose payloads are deep-copied from events, so
        mutating the result never aliases the log. Slot invalidation is
        NON-TRANSITIVE (authors list the transitive closure in `invalidates`)
        and is skipped when a write re-asserts the same value.
        """
        # Precompute slot specs once; first declaration wins (matches
        # Playbook.slot_spec semantics).
        specs: dict[str, SlotSpec] = {}
        interrupt_resume: dict[str, bool] = {}
        cancelled_by = cancels(playbook)
        guarded = {
            t.id: t.requires
            for t in (playbook.tools if playbook else ())
            if t.tier == "irreversible" and t.requires
        }
        steps = {
            p.id: {step.tool for step in p.steps}
            for p in (playbook.pipelines if playbook else ())
        }
        if playbook:
            for journey in playbook.journeys.values():
                for cp in journey.checkpoints:
                    for key, slot_spec in cp.slots.items():
                        specs.setdefault(key, slot_spec)
            for itr in playbook.interrupts:
                interrupt_resume[itr.id] = itr.resume
        s = cls()
        dead = _superseded_versions(log)
        # Advance ordinal for resume-stack aging. Superseded (rewound)
        # advances `continue` above before reaching the AdvanceEvent branch,
        # so they never bump it — dead detours don't age live ones.
        adv_seq = 0
        calls: list[ToolCallEvent | ToolResultEvent] = []
        sending: dict[str, ToolCallEvent] = {}
        for e in log.replay():
            s.version = e.version
            if isinstance(e, ToolCallEvent):
                calls.append(e)
                s.called_at[e.tool] = e.version
                if s.permission is not None:  # one go-ahead, one attempt
                    left = [t for t in s.permission.tools if t != e.tool]
                    s.permission = s.permission.model_copy(update={"tools": left})
            elif isinstance(e, ToolResultEvent) and e.reused:
                calls.append(e)  # the step has its answer without a request
            now: dict[str, Any] = {}
            if isinstance(e, ToolResultEvent) and e.ok and e.tool in guarded:
                now = {
                    k: s.slots[k].value if k in s.slots else None
                    for k in guarded[e.tool]
                }
                call = sending.get(e.tool)
                if call is not None and call.details is None:  # an older log
                    sending[e.tool] = call.model_copy(update={"details": now})
                elif call is not None:  # a tool of the same run may have changed one
                    for k, v in call.details.items():
                        if k not in s.slots or s.slots[k].by == "tool":
                            now[k] = v
            # Before the revert check: a revert does not un-send a request.
            track_request(s.requests, sending, e, cancelled_by)
            freed = track_sent(s.sent, sending, e, cancelled_by, s.slots)
            s.freed_tools.update(dict.fromkeys(freed, e.version))
            if isinstance(e, ToolResultEvent) and now:
                keys = [k for k, r in s.sent.items() if r.version == e.version]
                key = keys[0] if keys else sent_key(e.tool, now)
                key = key if key in s.sent else ""
                s.visit[e.tool] = Visit(key=key, details=now)
            if isinstance(e, ToolResultEvent) and not e.reused:
                refused = not e.ok and 400 <= (e.status or 0) < 500
                for tool, done in s.visit.items():
                    if e.store_as == "pipeline":
                        if cancelled_by.get(tool) in steps.get(e.tool, ()):
                            done.moved = done.key not in s.sent
                    elif cancelled_by.get(tool) == e.tool and not refused:
                        done.moved = False  # cancelled anew
            if isinstance(e, SpeechCorrectionEvent):
                # Speech-record fact, like utterances: applies even when its
                # version is superseded — a revert must not un-hear what the
                # caller heard, so this runs BEFORE the dead-version check.
                for i in range(len(s.transcript) - 1, -1, -1):
                    if s.transcript[i].version == e.utterance_version:
                        if not _heard_question(s.transcript[i].text, e) and all(
                            m.role != "assistant" for m in s.transcript[i + 1 :]
                        ):
                            s.spoke_from_version = 0  # a "yes" is not to that line
                        s.transcript[i] = TranscriptEntry(
                            role=s.transcript[i].role,
                            text=e.heard_text,
                            version=s.transcript[i].version,
                        )
                        break
                continue
            if isinstance(e, AgreementEvent) and (not e.given or e.version not in dead):
                # Rewinding does not undo a refusal, only a yes.
                s.agree(e)
                continue
            if e.version in dead and not isinstance(e, SessionStartEvent):
                # Rewound: the event's STATE effect is superseded. Speech is
                # irreversible — utterances stay in the transcript (and keep
                # the sticky language: the caller's language doesn't un-happen)
                # but stop counting toward checkpoint progress. SessionStart is
                # never superseded: the call's time anchor isn't conversational
                # state.
                if isinstance(e, UtteranceEvent):
                    s.transcript.append(
                        TranscriptEntry(role=e.role, text=e.text, version=e.version)
                    )
                    if e.role == "user" and e.language:
                        s.language = e.language
                    elif e.role == "assistant":
                        s.spoke_from_version = 0  # what it asked was undone
                continue
            if isinstance(e, UtteranceEvent):
                s.transcript.append(
                    TranscriptEntry(role=e.role, text=e.text, version=e.version)
                )
                if e.role == "user":
                    s.user_turns_in_checkpoint += 1
                    s.permission = None  # they may have changed their mind
                    if e.language:
                        # Adhere to the bridge's per-turn detection; sticky
                        # against a missing signal so an undetected turn never
                        # flips us.
                        # ponytail: trusts the bridge's script thresholds; add
                        # N-turn hysteresis only if [turn-trace] shows
                        # oscillation.
                        s.language = e.language
                elif e.role == "assistant":
                    s.spoke_from_version = (
                        (e.spoke_from_version or 0) if e.complete else 0
                    )
            elif isinstance(e, SlotWriteEvent):
                spec = specs.get(e.key)
                if spec and spec.authoritative and e.by == "talker":
                    continue  # authoritative slots are Director/tool-only
                skey = _ekey(e.entity, e.key)
                existing = s.slots.get(skey)
                if (
                    existing
                    and existing.status == "confirmed"
                    and e.status == "provisional"
                    and not e.correction
                ):
                    continue  # never downgrade (except a caller correction)
                unchanged = existing is not None and existing.value == e.value
                if e.by != "tool":
                    stale = spec.invalidates if spec and not unchanged else ()
                    new = {_ekey(e.entity, dep): None for dep in stale}
                    new.pop(skey, None)
                    if existing is None or _same(existing.value) != _same(e.value):
                        new[skey] = e.value
                    for done in s.visit.values():
                        done.details.update(
                            {k: v for k, v in new.items() if k in done.details}
                        )
                s.slots[skey] = SlotValue(
                    value=copy.deepcopy(e.value),
                    status=e.status,
                    by=e.by,
                    version=e.version,
                    entity=e.entity,
                )
                if spec and not unchanged:
                    for dep in spec.invalidates:
                        if dep != e.key:
                            s.slots.pop(_ekey(e.entity, dep), None)
                            s.tool_results.pop(dep, None)
            elif isinstance(e, AdvanceEvent):
                if e.from_checkpoint:
                    s.completed.append(e.from_checkpoint)
                # Resume bookkeeping: a resume=True interrupt records the step we
                # are leaving so the detour can return to it; the synthesized
                # "resume" advance pops that entry. entered_via_resume tracks
                # whether the checkpoint we just entered is such a detour target.
                adv_seq += 1
                entered_via_resume = False
                if e.rule.startswith("interrupt:") and e.from_checkpoint:
                    _iid = e.rule.split(":", 1)[1]
                    if interrupt_resume.get(_iid):
                        s.resume_stack = s.resume_stack + [e.from_checkpoint]
                        s.resume_stack_seq = s.resume_stack_seq + [adv_seq]
                        entered_via_resume = True
                elif e.rule == "resume" and s.resume_stack:
                    s.resume_stack = s.resume_stack[:-1]
                    s.resume_stack_seq = s.resume_stack_seq[:-1]
                    # Nested unwind: entries left after the pop mean the step
                    # we just resumed INTO is itself the outer detour's target,
                    # so the next quiet turn must keep unwinding to the top
                    # entry rather than stranding it until expiry.
                    entered_via_resume = bool(s.resume_stack)
                s.entered_via_resume = entered_via_resume
                # Expire stale entries oldest-first: an entry stranded for
                # more than _RESUME_STACK_MAX_AGE advances would teleport the
                # caller backward if ever "resumed".
                while (
                    s.resume_stack
                    and adv_seq - s.resume_stack_seq[0] > _RESUME_STACK_MAX_AGE
                ):
                    s.resume_stack = s.resume_stack[1:]
                    s.resume_stack_seq = s.resume_stack_seq[1:]
                s.checkpoint_id = e.to_checkpoint
                s.checkpoint_entered_version = e.version
                s.visit = {}
                s.entered_rule = e.rule
                if s.permission_refused and s.user_turns_in_checkpoint:
                    # They said no: no later step acts on what was agreed before.
                    s.agree(AgreementEvent(given=False, version=e.version))
                s.permission, s.permission_refused, s.refusals = None, False, 0
                s.user_turns_in_checkpoint = 0
                s.silence_count = 0
                # A steer note is advice for the current step; it must not
                # bleed into the next checkpoint.
                s.steering_note = None
                s.steering_kind = "steer"
            elif isinstance(e, SteeringNoteEvent):
                s.steering_note, s.steering_kind = e.text, e.kind
                s.steering_version = e.version
            elif isinstance(e, ToolCallEvent):
                s.tool_call_counts[e.tool] = s.tool_call_counts.get(e.tool, 0) + 1
            elif isinstance(e, ToolResultEvent):
                if e.ok:
                    s.failed_tools.pop(e.tool, None)
                elif e.store_as != "pipeline":  # that one names a pipeline
                    s.failed_tools[e.tool] = e.status
                (s.unsure_tools.add if e.unknown else s.unsure_tools.discard)(e.tool)
                if e.store_as:
                    s.tool_results[e.store_as] = _tool_result(e)
                else:
                    s.unstored_results[e.tool] = _tool_result(e)
            elif isinstance(e, PermissionEvent):
                s.permission = e if e.granted else None
                s.permission_refused = not e.granted
                s.refusals += e.counted
            elif isinstance(e, EnvWriteEvent):
                s.env[e.key] = e.value
            elif isinstance(e, ScratchpadEvent):
                s.scratchpad.append(e.text)
            elif isinstance(e, SummaryEvent):
                s.summary = e.text
            elif isinstance(e, ExternalEvent):
                if e.kind == "silence":
                    s.silence_count += 1
            elif isinstance(e, SessionStartEvent):
                try:
                    s.now = datetime.fromisoformat(e.started_at)
                except (ValueError, TypeError):
                    s.now = None
            elif isinstance(e, SessionEndEvent):
                s.ended, s.outcome = True, e.outcome
        s.tools_called = {
            c.tool for c in calls if c.version > s.checkpoint_entered_version
        }
        return s

    def outcome_lines(self) -> str:
        """What the tools did, oldest first, for a model that has to go by it.
        No data: only whether each worked."""
        results = [*self.tool_results.items(), *self.unstored_results.items()]
        return (
            "\n".join(
                f"- {key}: ok={r.ok} status={r.status}"
                for key, r in sorted(results, key=lambda kr: kr[1].version)
            )
            or "(none)"
        )

    # convenience used by expr judge and renderer
    def agree(self, e: AgreementEvent) -> None:
        """Fold ``e``: the caller's yes, or that it was taken back."""
        if e.given and e.tools:
            self.agreed_tools |= set(e.tools)
            for tool in e.tools:
                self.freed_tools.pop(tool, None)
            return
        self.taken_back, self.agreed_tools = 0 if e.given else e.version, set()
        if e.given:
            self.freed_tools = {}

    @property
    def disagreed_at(self) -> int:
        """Version at which an agreement last ended; 0: all of it stands."""
        return max(self.taken_back, *self.freed_tools.values(), 0)

    def slot_value(self, key: str, entity: str = "caller") -> Any:
        """Return the slot's value, or None when the slot is unset."""
        sv = self.slots.get(_ekey(entity, key))
        return sv.value if sv else None

    def confirmed(self, keys: list[str], entity: str = "caller") -> bool:
        """True when every key is filled with a confirmed value."""
        return all(
            _ekey(entity, k) in self.slots
            and self.slots[_ekey(entity, k)].status == "confirmed"
            for k in keys
        )

    def filled(self, keys: list[str], entity: str = "caller") -> bool:
        """True when every key has a value (provisional or confirmed)."""
        return all(_ekey(entity, k) in self.slots for k in keys)
