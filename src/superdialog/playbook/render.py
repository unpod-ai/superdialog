"""Render the Talker's view: priority-packed, token-budgeted (design doc §3).

The system block (persona, guidance, steering note, slots, computed views,
summary) is protected; only the recent transcript (packed newest-first) is
droppable under budget pressure. Env lane is NEVER rendered.
Guidance/say_verbatim are Jinja templates over {slots, views, results}.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from jinja2 import ChainableUndefined, TemplateError
from jinja2.sandbox import SandboxedEnvironment
from pydantic import BaseModel, Field

from ..llm.prompt_cache import CACHE_PREFIX_KEY
from ._guidelines import DATE_DISCIPLINE, compose_guidelines, datetime_anchor_line
from ._spoken import hindi_words
from .expr import ExprError, evaluate
from .holds import failed_tools, find_hold, not_done_text
from .models import Playbook
from .state import ConversationState, TranscriptEntry

_log = logging.getLogger(__name__)

# Sandboxed: templates come from playbook artifacts (optimizer-generated),
# so attribute-walking SSTI payloads must be blocked, not executed.
# ChainableUndefined: compiled flows chain through possibly-missing results
# ({{ results.x.data.name|default('there') }}) — attribute access on a
# missing root must defer to the |default filter, not raise mid-speech.
_jinja = SandboxedEnvironment(undefined=ChainableUndefined, autoescape=False)
# {{ price|hindi_words }}: a figure spoken correctly, not left to the model.
_jinja.filters["hindi_words"] = hindi_words

# Small share of the token budget reserved for recent transcript, so that even
# on a KB-heavy step (where the KB block is injected) the Talker still sees the
# last few turns and doesn't re-greet / re-ask answered slots. Kept small — the
# KB is no longer in the system block on ordinary turns, so transcript fits the
# general budget anyway; this is just a safety floor for the KB-answer step. At a
# tiny budget it rounds to ~0, preserving graceful degradation.
_TRANSCRIPT_BUDGET_FRACTION = 0.2

# Fixed ceiling on the rendered knowledge_base block, independent of
# token_budget: token_budget is a prompt-packing PREFERENCE (how much to
# include), not the Talker model's actual context window. A small/fast
# Talker model (chosen for latency) can choke on a large knowledge_base
# dumped wholesale regardless of how generous token_budget is configured.
# Real incident: a ~47KB knowledge_base injected verbatim on a KB-answering
# checkpoint produced a single truncated word ("Since", "दो") instead of a
# real reply, on two different Talker/Director model pairs -- the KB size
# was the common factor, not the model choice or token_budget value.
_KB_MAX_TOKENS = 8000


_LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "pa": "Punjabi",
    "ur": "Urdu",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "gu": "Gujarati",
    "bn": "Bengali",
    "or": "Odia",
}


def _language_directive(language: str) -> str:
    """Per-turn 'reply in the caller's detected language' block.

    Rendered OUTSIDE the cached prefix (language is per-turn), so a switch
    never invalidates the prompt cache. Reinforces VOICE_CORE's language
    rule with the bridge-detected language as a concrete, current signal.
    """
    code = language.split("-")[0].strip().lower()
    name = _LANGUAGE_NAMES.get(code, language)
    head = "## Caller language (this turn)\n"
    if code == "hi":
        return head + (
            "The caller is speaking Hindi. Reply in natural Hinglish (Hindi "
            "with English technical terms), not pure English. Do not switch "
            "languages unless the caller does."
        )
    if code == "en":
        return head + (
            "The caller is speaking English. Reply in English. Do not switch "
            "languages unless the caller does."
        )
    return head + (
        f"The caller is speaking {name}. Reply in {name}; keep professional "
        "terms in English. Do not switch languages unless the caller does."
    )


def estimate_tokens(text: str) -> int:
    """Cheap token estimate: ~4 UTF-8 bytes per token, floor of 1.

    Byte-based so non-Latin scripts (e.g. Devanagari at 3 bytes/char,
    which also tokenizes worse) don't blow past the budget.
    TODO: wire the real Talker tokenizer in Task 9+.
    """
    return max(1, len(text.encode("utf-8")) // 4)


class RenderedView(BaseModel):
    """The Talker's packed prompt plus the state version it rendered."""

    messages: list[dict[str, str]] = Field(default_factory=list)
    spoke_from_version: int = 0
    # Oldest transcript entries the budget could not fit. Non-zero means those
    # turns left the Talker's view entirely, so the post-turn compactor
    # (compact.py) folds them into the protected summary instead of letting
    # them vanish. Counted from the head of state.transcript.
    dropped: int = 0


def _active_slots(pb: Playbook, state: ConversationState) -> dict[str, Any]:
    """Slots under flat names for the *current* checkpoint's entity.

    When ``not pb.multi_entity`` this is exactly today's
    ``{k: v.value for k, v in state.slots.items()}`` (caller slots are stored
    bare). When multi_entity, the active entity's namespaced slots are exposed
    under stripped flat names overlaying the caller's, so ``{{ slots.dob }}``
    at the partner checkpoint resolves to the partner's value.
    """
    flat = {k: v.value for k, v in state.slots.items()}
    if not pb.multi_entity:
        return flat
    cp = pb.checkpoint(state.checkpoint_id) if state.checkpoint_id else None
    entity = cp.entity if cp else "caller"
    if entity == "caller":
        # caller keeps bare keys; drop any namespaced slots from the flat view
        return {k: v for k, v in flat.items() if ":" not in k}
    prefix = f"{entity}:"
    # caller bare slots, overlaid by the active entity's stripped slots
    slots = {k: v for k, v in flat.items() if ":" not in k}
    for k, v in flat.items():
        if k.startswith(prefix):
            slots[k[len(prefix) :]] = v
    return slots


def visible_transcript(pb: Playbook, state: ConversationState) -> list[TranscriptEntry]:
    """The transcript slice the current checkpoint's context strategy allows.

    ``append`` (the default) returns it whole. ``reset`` and
    ``reset_with_summary`` return only what was said since this checkpoint was
    entered -- plus, always, the final entry.

    That last clause is not a nicety. The utterance that CAUSED the advance is
    logged before the AdvanceEvent, so its version is lower and a strict cut
    would hide it: the checkpoint would be left answering a question absent
    from its own prompt. Keeping the newest entry is what makes reset usable.

    Shared with the Director so both halves of the engine see the same window.
    """
    cp = pb.checkpoint(state.checkpoint_id) if state.checkpoint_id else None
    if pb.context_for(cp) == "append":
        return list(state.transcript)
    boundary = state.checkpoint_entered_version
    kept = [e for e in state.transcript if e.version >= boundary]
    if not kept and state.transcript:
        return [state.transcript[-1]]
    return kept


def template_namespace(pb: Playbook, state: ConversationState) -> dict[str, Any]:
    """Build the {slots, views, results} namespace for Jinja templates."""
    views: dict[str, Any] = {}
    for name, expr in pb.views.items():
        try:
            # env is never renderer-visible: shadow it so a view expr like
            # "env.ACCESS_TOKEN" evaluates to None and is dropped by the
            # Reference-data filter. Tool when:/url templates (Director-side)
            # still access env legitimately.
            views[name] = evaluate(expr, state, extra={"env": None})
        except ExprError:
            views[name] = None
    return {
        "slots": _active_slots(pb, state),
        "views": views,
        "results": {
            k: {"ok": r.ok, "status": r.status, "data": r.data, "error": r.error}
            for k, r in state.tool_results.items()
        },
        # Attempt count per tool id, so guidance can ground on "did this
        # actually run". `results` cannot answer that: a tool skipped by its
        # own `when:` guard emits no ToolResultEvent, so results.X is absent
        # and reads exactly like a call that ran and found nothing -- which is
        # how a checkpoint came to tell callers it had just checked
        # availability across four turns of a session with zero availability
        # calls. defaultdict so an unseen id is 0 and compares equal to 0,
        # rather than a ChainableUndefined that silently fails every ==.
        "calls": defaultdict(int, state.tool_call_counts),
    }


def render_template(
    text: str,
    pb: Playbook,
    state: ConversationState,
    ns: dict[str, Any] | None = None,
) -> str:
    """Render a Jinja template over {slots, views, results}.

    Callers rendering repeatedly for the same state should pass a
    precomputed ``ns=`` to avoid re-evaluating views on every call.
    """
    namespace = ns if ns is not None else template_namespace(pb, state)
    try:
        return _jinja.from_string(text).render(**namespace)
    except TemplateError:
        # An authoring typo (undefined name, broken syntax) or a sandbox
        # SecurityError (a TemplateError subclass) must never crash the
        # speaking path: degrade to the raw text, which surfaces the
        # un-rendered template in transcripts as the debugging signal.
        return text


# The Director's routing decisions come entirely from cp.advance_when (a
# separate, structured field of `when`/`to` rules) -- director.py's
# _verdict_prompt never references cp.guidance at all. So free-text
# instructions in cp.guidance like "call collect_to_check_availability
# immediately" serve no functional purpose for either engine: the Director
# never reads them, and the Talker has no real tool-calling channel to obey
# them with. Yet the Talker IS the sole consumer of this field (see
# _system_block below) -- a weak model told to "call X" with no way to
# actually do so hallucinates fake tool-call syntax instead (JSON dumps,
# <|tool_call|> tags, self-closing <call:X/> tags -- see the filters in
# talker.py that exist purely to catch what leaks past this). This strips
# the trigger at the source instead of only catching it after the fact.
#
# Snake_case identifiers never appear in genuine caller-facing prose in
# this domain (no course name, date, or greeting line uses one), so a
# call-type verb near one is a reliable, low-false-positive signal of a
# routing directive rather than real spoken-style guidance. "call back"/
# "call you"/"call the club" survive untouched since there's no snake_case
# token nearby.
_ROUTING_CLAUSE_RE = re.compile(
    r"\b(?:call|invoke|fire|emit)\b[^.!?\n]{0,60}?\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b",
    re.IGNORECASE,
)
# Splits on sentence-ending punctuation followed by whitespace and a
# capital letter -- deliberately conservative so a quoted period inside a
# clause (e.g. "say 'Okay.' then call...") is NOT treated as a sentence
# boundary (the char right after the quote is lowercase, so it survives as
# one unit). When a routing clause is fused with caller-facing text in the
# same sentence this way, the whole sentence drops together -- an accepted
# trade-off: the sentence-length case (this splitter's target) is the
# common shape in the source playbook, and the fused case's caller-facing
# fragment lost is minor phrasing the Talker can still infer.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _strip_routing_directives(text: str) -> str:
    """Drop guidance sentences instructing the Talker to 'call' an internal
    action/edge id. See module comment above for the rationale/trade-offs."""
    if not text:
        return text
    out_lines = []
    for line in text.split("\n"):
        sentences = _SENTENCE_SPLIT_RE.split(line)
        kept = [s for s in sentences if not _ROUTING_CLAUSE_RE.search(s)]
        out_lines.append(" ".join(kept).strip())
    return "\n".join(out_lines)


def _known_info(pb: Playbook, state: ConversationState) -> str:
    """Body of the "Known information" block.

    Off (or single-entity): today's flat list verbatim. When multi_entity,
    group slots by ``SlotValue.entity`` under ``caller:`` / ``partner:``
    headers, with keys stripped of their entity prefix under each.
    """
    if not pb.multi_entity:
        return "\n".join(f"- {k}: {v.value}" for k, v in state.slots.items())
    by_entity: dict[str, list[str]] = {}
    for k, v in state.slots.items():
        bare = k.split(":", 1)[1] if ":" in k else k
        by_entity.setdefault(v.entity, []).append(f"  - {bare}: {v.value}")
    return "\n".join(
        f"{entity}:\n" + "\n".join(lines) for entity, lines in by_entity.items()
    )


def _system_block(
    pb: Playbook, state: ConversationState, has_memory: bool = False
) -> tuple[str, str]:
    ns = template_namespace(pb, state)
    cp = pb.checkpoint(state.checkpoint_id) if state.checkpoint_id else None
    blocks = compose_guidelines(
        pb.guidelines,
        has_summary=bool(state.summary),
        # Checkpoint.handover lands in a later task; getattr default keeps this a
        # safe no-op until then.
        handover=bool(cp and getattr(cp, "handover", False)),
    )
    # state.now is session-frozen via runtime.start(); the wall-clock fallback is
    # the degraded test path (not cache-stable).
    now = state.now or datetime.now(timezone.utc)
    anchor = datetime_anchor_line(now)
    # Opt-in runtime trace (SUPERDIALOG_GUIDELINES_DEBUG=1): confirms the framework
    # voice-guideline block + date anchor are actually fed into the Talker prompt,
    # and flags double-injection when a persona already carries a guideline block
    # (e.g. the playground's own _with_default_guidelines append).
    # Per-turn guideline/slot trace at DEBUG. `fed` enumerates every guideline
    # chunk active this turn — the default voice spine sections plus the
    # conditionals (memory/handover/date-discipline/strict) — so it's clear
    # which planned guidelines are feeding and which are gated off. (Was a
    # stdout print; hosts configure logging, so DEBUG is the right channel.)
    fed = list(blocks.static and blocks.sections or [])
    if blocks.memory_guard:
        fed.append("memory_guard")
    if blocks.handover:
        fed.append("handover")
    fed.append("date_discipline")  # always fed to the Talker (cache prefix)
    if cp and (cp.say_verbatim is not None or getattr(cp, "strict", False)):
        fed.append("strict_verbatim")
    _log.debug(
        "[guidelines] checkpoint=%s channel=%s anchor_from_log=%s "
        "persona_already_has_guidelines=%s fed=%s",
        state.checkpoint_id,
        pb.guidelines.channel,
        state.now is not None,
        "DEFAULT VOICE GUIDELINES" in pb.persona,
        fed,
    )
    # Per-turn brain-side trace (slot KEYS only — never values, so PII like
    # name/dob never reaches the log). `version` is the event-log counter, NOT
    # the bridge turn_id; true cross-process correlation is a later follow-up.
    _log.debug(
        "[turn-trace] side=brain version=%s checkpoint=%s lang=%s fed=%s slots=%s",
        state.version,
        state.checkpoint_id,
        state.language or "-",
        fed,
        sorted(state.slots.keys()),
    )
    # persona + static guideline block + date anchor are session-constant, so
    # together they form the stable cacheable prefix. Persona stays FIRST so the
    # existing persona-leads invariant holds.
    prefix_parts = [pb.persona.strip()]
    if blocks.static:
        prefix_parts.append(blocks.static)
    prefix_parts.append(anchor)
    # DATE_DISCIPLINE feeds the Talker unconditionally: the anchor line alone
    # doesn't stop weaker models computing ages/durations from their training-prior
    # year (born-2019 → "3–4 yrs"). It's session-constant, so the cache prefix holds.
    prefix_parts.append(DATE_DISCIPLINE.strip())
    cache_prefix = "\n\n".join(p for p in prefix_parts if p)

    parts: list[str] = [cache_prefix]
    # "Direction" (steer) notes appear before step guidance so the guidance
    # text — which is more specific and may explicitly override the note —
    # lands later in the context and takes precedence with the LLM.
    # "Correction" (repair) notes appear after guidance: they are high-priority
    # fixes (e.g. "you already have name=X; acknowledge it") that must override.
    if state.steering_note and state.steering_kind == "steer":
        parts.append(f"## Direction from supervisor\n{state.steering_note}")
    if cp:
        guidance = _strip_routing_directives(
            render_template(cp.guidance, pb, state, ns=ns)
        )
        parts.append(f"## Current step: {cp.id}\nGoal: {cp.goal}\n{guidance}".strip())
        missing = [
            k for k, s in cp.slots.items() if s.required and k not in state.slots
        ]
        if missing:
            parts.append("Still needed: " + ", ".join(missing))
        if cp.never_say:
            parts.append("Never say: " + "; ".join(cp.never_say))
    if blocks.handover:
        parts.append(blocks.handover)
    hold = find_hold(pb, state)
    if hold is not None and hold.note != state.steering_note and not state.ended:
        parts.append(f"## Correction from supervisor\n{hold.note}")
    failed = [t for t in failed_tools(pb, state) if t.id not in state.unsure_tools]
    if failed:
        parts.append(f"## Correction from supervisor\n{not_done_text(failed)}")
    unsure = [
        f"'{r.tool}' ({', '.join(f'{k}: {v}' for k, v in (r.details or {}).items())})"
        for r in state.sent.values()
        if r.unknown
    ] + [f"'{t}'" for t in sorted(state.unsure_tools) if not pb.tool(t).requires]
    if unsure:
        parts.append(
            f"## Result unknown\nNo answer came back to {', '.join(unsure)}: it may "
            "or may not have gone through. Unless a later result settles it, say "
            "that it could not be confirmed. Never say that it was done or that it "
            "failed, and do not offer to try again with the same details."
        )
    if state.steering_note and state.steering_kind != "steer":
        label = "Correction" if state.steering_kind == "repair" else "Direction"
        parts.append(f"## {label} from supervisor\n{state.steering_note}")
    if state.language:
        parts.append(_language_directive(state.language))
    if state.slots:
        parts.append("## Known information\n" + _known_info(pb, state))
    view_lines = "\n".join(
        f"- {k}: {v}" for k, v in ns["views"].items() if v not in (None, [], {})
    )
    if view_lines:
        parts.append("## Reference data\n" + view_lines)
    if state.summary:
        parts.append("## Earlier in this conversation\n" + state.summary)
        if blocks.memory_guard:
            parts.append(blocks.memory_guard)
    # Global knowledge base: answer off-flow questions in-context, then resume
    # the current step (the drift fix). Rendered through the same Jinja sandbox,
    # so an authoring typo degrades to raw text and never crashes the speaking
    # path. When the KB is empty the prompt is byte-identical to before, so
    # existing playbooks are unaffected.
    # Inject the (potentially large) KB into the Talker's prompt ONLY on steps
    # that actually use it — instead of every turn. Keeps the Talker lean and
    # fast (its whole point) and stops the KB from eating the token budget on
    # greeting/slot-capture turns. Off-flow questions are routed to the KB
    # step by the global_kb_query interrupt. An explicit cp.uses_kb wins; the
    # legacy substring heuristic remains for un-annotated checkpoints (it also
    # fires on steps that merely MENTION knowledge_base, e.g. a qualify step's
    # fallback branch — annotate those uses_kb=false to reclaim the tokens).
    cp_uses_kb = cp is not None and (
        cp.uses_kb
        if cp.uses_kb is not None
        else "knowledge_base" in (cp.guidance or "")
    )
    kb = (
        render_template(pb.knowledge_base, pb, state, ns=ns).strip()
        if pb.knowledge_base and cp_uses_kb
        else ""
    )
    if kb and estimate_tokens(kb) > _KB_MAX_TOKENS:
        before = estimate_tokens(kb)
        kb = kb.encode("utf-8")[: _KB_MAX_TOKENS * 4].decode("utf-8", errors="ignore")
        kb = kb.rstrip() + "\n...(knowledge base truncated)"
        _log.warning(
            "[render] knowledge_base truncated %d -> ~%d estimated tokens "
            "(checkpoint=%s) -- scope uses_kb content per step instead of "
            "relying on truncation",
            before,
            _KB_MAX_TOKENS,
            cp.id if cp else "?",
        )
    if kb:
        parts.append("## Knowledge base\n" + kb)
        parts.append(
            "If the caller asks something covered by the Knowledge base but "
            "outside the current step's goal, answer briefly from the Knowledge "
            "base, then steer back to the current step's goal; do not abandon "
            "the current step."
        )
        fact_sources = "Known information, Reference data, or the Knowledge base"
    else:
        fact_sources = "Known information or Reference data"
    if has_memory:
        # Otherwise this rule would forbid the passages, and contradict their own.
        parts.append(
            f"Only state facts present in {fact_sources}, or in the Reference "
            "passages; if asked something not there, follow the rule given with "
            "the Reference passages, and if there are none, say you are checking."
        )
    else:
        parts.append(
            f"Only state facts present in {fact_sources}; "
            "if asked something not there, say you are checking."
        )
    return "\n\n".join(p for p in parts if p), cache_prefix


def render_view(
    pb: Playbook,
    state: ConversationState,
    token_budget: int = 40000,
    passages: str = "",
    has_memory: bool = False,
) -> RenderedView:
    """Pack the Talker's view into ``token_budget`` estimated tokens.

    ``passages``, a memory's block for this turn, goes just before the caller's
    latest message, on top of the budget: counted in it, it would push out turns
    that the rolling summary never sees. ``has_memory`` changes the fact rule.
    """
    system, cache_prefix = _system_block(pb, state, has_memory)
    used = estimate_tokens(system)
    chat: list[dict[str, str]] = []
    # Recent transcript gets a reserved share of the budget so a large system
    # block (persona + full KB) can't starve the Talker of the running dialogue
    # — otherwise it re-greets / re-asks answered slots. Newest-first up to the
    # reserved amount, then older turns fill any leftover general budget.
    transcript_reserve = int(token_budget * _TRANSCRIPT_BUDGET_FRACTION)
    used_transcript = 0
    visible = visible_transcript(pb, state)
    for i, entry in enumerate(reversed(visible)):
        cost = estimate_tokens(entry.text) + 4
        within_reserve = used_transcript + cost <= transcript_reserve
        within_budget = used + cost <= token_budget
        # The newest entry is the caller's current utterance (the agent logs it
        # before rendering), so it is never droppable: a Talker that cannot see
        # what was just said can only guess. Pipecat calls this floor
        # ``min_messages_after_summary``; for us one turn is the whole of it.
        if i > 0 and not (within_reserve or within_budget):
            break
        chat.append({"role": entry.role, "content": entry.text})
        used += cost
        used_transcript += cost
    chat.reverse()
    # Counted BEFORE the placeholder below, which is not a kept turn. Measured
    # against the VISIBLE transcript, so this keeps meaning "what the budget
    # could not fit" -- history hidden by a reset is a separate concern, and
    # only ``reset_with_summary`` asks for it to be preserved (see
    # PlaybookAgent._compact_dropped_turns).
    dropped = len(visible) - len(chat)
    # Some providers (Anthropic) require at least one non-system message.
    # When the transcript is empty (opening greeting) or the entire history
    # was truncated by the token budget, inject a minimal placeholder so the
    # message list is always valid for all providers.
    # Those providers also require the FIRST non-system message to be a user
    # turn. The recent-turn floor above can leave an assistant turn at the
    # head (budget so tight only one entry fits, and that entry is the agent's
    # own last line), which would be rejected outright -- so the placeholder
    # covers that case too, not just the empty one.
    if not chat:
        chat = [{"role": "user", "content": "[start]"}]
    elif chat[0]["role"] != "user":
        chat.insert(0, {"role": "user", "content": "[start]"})
    if passages:
        latest = max(i for i, m in enumerate(chat) if m["role"] == "user")
        chat.insert(latest, {"role": "system", "content": passages})
    # Mark the stable prompt prefix (persona + static guideline block + anchor,
    # all session-constant) so the provider seam can cache it. The private key
    # is stripped (or split into cache blocks) at the provider seam; ``content``
    # itself stays a bare string here.
    sys_msg: dict[str, str] = {"role": "system", "content": system}
    if cache_prefix and system.startswith(cache_prefix):
        sys_msg[CACHE_PREFIX_KEY] = cache_prefix
    return RenderedView(
        messages=[sys_msg, *chat],
        spoke_from_version=state.version,
        dropped=dropped,
    )
