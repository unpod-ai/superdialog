"""PromptAgent — a tool-calling prompt engine implementing the Agent protocol.

A system prompt, a model, and model-chosen tools. No flow, no checkpoints, no
Director: every turn sends the prompt plus history to the model, runs any tools
it asks for, and streams back the reply. This is the engine behind a voice
platform's ``Prompt(...)`` agent; it is host-agnostic (text in, text out) and
imports nothing from audio, Pipecat, LiveKit or any host platform.

What it owns, and :class:`~superdialog.agents.LLMAgent` does not:

* the tool-round loop: up to :attr:`PromptAgent.MAX_TOOL_ROUNDS` rounds, then
  one closing round with ``tool_choice="none"`` so a turn never ends silent;
* tool execution that never raises into the turn;
* history that keeps finished tool rounds, so later turns see tool results;
* recording only what was actually streamed when the consumer closes
  :meth:`PromptAgent.stream` early (a barge-in);
* a system note for each tool a barge-in hid from history;
* cued replies (:meth:`greet`, :meth:`recover`) whose cue is never recorded;
* :meth:`correct_last_reply`, to make history match what was heard;
* one lookup per caller turn in an optional memory, never kept in history;
* synchronous observation hooks (:class:`PromptHooks`) for the host's
  telemetry, liveness and metering.

Ported from supervoice's ``DirectPromptMachine``; the voice-only parts (voice
guardrails, date anchor, liveness, metering, latency rows) stay in the host and
attach through ``system_extras``, ``directive=``, an ``LLMProvider`` decorator
and the hooks.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..agent import TurnResult
from ..chat_context import ChatContext, ChatMessage
from ..llm.provider import LLMProvider
from ..llm.resolver import resolve_llm
from ..memory.protocol import (
    MemoryQuery,
    MemoryResult,
    TurnMemory,
    build_query,
    passages_block,
    recall_safely,
    remember_safely,
)
from ..stream import StreamChunk

if TYPE_CHECKING:
    from ..playbook.toolexec import PythonToolFn

_log = logging.getLogger(__name__)


class _RoundBreak(str):
    """Marker type for :data:`ROUND_BREAK`; recognised by ``round_break``."""

    round_break = True


#: Yielded by :meth:`PromptAgent.stream` between two model rounds of one turn,
#: after a round that spoke and then asked for tools. It is an EMPTY string, so
#: a consumer that only joins chunks is unaffected. A voice host checks
#: ``getattr(chunk, "round_break", False)`` and flushes its TTS buffer, so the
#: round's words ("one moment, checking") are spoken before the tools run.
ROUND_BREAK: str = _RoundBreak("")


@dataclass(frozen=True)
class RoundInfo:
    """Which provider call is starting or streaming: turn and round number."""

    turn: int
    round: int


@dataclass
class RoundRecord:
    """Everything one provider call did, passed to ``on_round_end``.

    Times are ``time.perf_counter()`` readings. ``first_token_at`` is ``None``
    for a round that produced no text (a tool-only round): reporting zero there
    would read as an instant model.
    """

    turn: int
    round: int
    messages: list[dict[str, Any]]
    started: float
    first_token_at: float | None
    ended: float
    usage: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    error: BaseException | None = None
    #: The provider's model id, or "" when it does not expose one.
    model: str = ""


@dataclass
class PromptHooks:
    """Optional, synchronous observation hooks for :class:`PromptAgent`.

    Each runs on the hot path, so keep them cheap. A hook that raises is
    logged and ignored: telemetry must never break a turn.
    """

    #: Before each provider call.
    on_round_start: Callable[[RoundInfo], None] | None = None
    #: On the first speakable chunk of a round.
    on_first_token: Callable[[RoundInfo], None] | None = None
    #: After each provider call, from ``finally`` (fires on interrupt/error).
    on_round_end: Callable[[RoundRecord], None] | None = None
    #: Before a tool runs, with its name.
    on_tool_start: Callable[[str], None] | None = None
    #: After a tool returns (or fails, or is interrupted), with its name.
    on_tool_end: Callable[[str], None] | None = None
    #: For every provider chunk, including tool-delta and usage-only chunks.
    on_activity: Callable[[], None] | None = None


def _as_chat_tool(schema: dict[str, Any]) -> dict[str, Any]:
    """One tool schema in the nested shape chat-completions expects.

    Accepts the flat Responses-API form (``{type, name, description,
    parameters}``) too, so one definition of each tool serves both.
    """
    if "function" in schema:
        return schema
    return {
        "type": "function",
        "function": {
            "name": schema.get("name", ""),
            "description": schema.get("description", ""),
            "parameters": schema.get("parameters", {"type": "object"}),
        },
    }


def _merge_tool_deltas(deltas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reassemble streamed tool-call fragments into whole calls.

    A call arrives in pieces keyed by ``index``: the name in one chunk, the
    JSON arguments a few characters at a time. Fragments are concatenated per
    index and nothing is parsed until the end.
    """
    calls: dict[int, dict[str, Any]] = {}
    for delta in deltas:
        idx = int(delta.get("index") or 0)
        call = calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
        if delta.get("id"):
            call["id"] = str(delta["id"])
        fn = delta.get("function") or {}
        if fn.get("name"):
            call["name"] = str(fn["name"])
        if fn.get("arguments"):
            call["arguments"] += str(fn["arguments"])
    return [calls[i] for i in sorted(calls) if calls[i]["name"]]


def _tool_request(reply: str, calls: list[dict[str, Any]]) -> dict[str, Any]:
    """The assistant message that requested ``calls``, as the model sent it."""
    return {
        "role": "assistant",
        "content": reply or None,
        "tool_calls": [
            {
                "id": c["id"] or f"call_{i}",
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
            }
            for i, c in enumerate(calls)
        ],
    }


def _system(*contents: str | None) -> list[dict[str, Any]]:
    """A system message for each of ``contents`` that is not empty."""
    return [{"role": "system", "content": c} for c in contents if c]


def _joined(parts: list[str]) -> str:
    return " ".join(p for p in parts if p).strip()


def _content_text(content: Any) -> str:
    """The words in a message's content: a string, or the text parts of a list."""
    parts = content if isinstance(content, list) else [{"text": content}]
    texts = [p.get("text") for p in parts if isinstance(p, dict)]
    return _joined([t for t in texts if isinstance(t, str)])


#: A tool call the model wrote as TEXT: Gemma's ``<|tool_call>call:name{...}``
#: (any tool tag), or ``call:name{...}`` once the server strips special tokens.
_TOOL_CALL_TEXT_RE = re.compile(
    r"<\|?\s*/?\s*tool_call\s*[|>]|(?<!\S)call:(?=[A-Za-z_])", re.IGNORECASE
)
#: How such a call starts: a tail that is a prefix of one is held back.
_TOOL_CALL_OPENERS = ("call:", "<|tool_call", "<tool_call")


def _tool_call_tail(text: str) -> int:
    """Where a trailing fragment that may still open a tool call starts.

    ``len(text)`` when there is none: ``"... ca"`` waits for ``"ll:x"``.
    """
    for start in (max(text.rfind(" "), text.rfind("\n")) + 1, text.rfind("<")):
        frag = text[start:].lower() if start >= 0 else ""
        if frag and any(o.startswith(frag) for o in _TOOL_CALL_OPENERS):
            return start
    return len(text)


class _SpeechOnly:
    """The closing round's text, cut where a tool call written as text starts.

    With no tools offered (or with ``tool_choice="none"`` a self-hosted server
    ignores) the model may still write a call, which comes back as content. It
    must reach neither the listener nor history. A tail that may still grow
    into one is held until it can be told apart.
    """

    def __init__(self) -> None:
        self.held = ""
        self.dropped = ""

    def feed(self, text: str) -> str:
        if self.dropped or not text:
            return ""
        self.held += text
        found = _TOOL_CALL_TEXT_RE.search(self.held)
        if found:
            # Only the call's name is kept: its arguments carry caller data.
            self.dropped = self.held[found.start() :].split("{", 1)[0][:80] or "?"
            self.held = self.held[: found.start()]
        cut = len(self.held) if self.dropped else _tool_call_tail(self.held)
        out, self.held = self.held[:cut], self.held[cut:]
        return out

    def flush(self) -> str:
        out = "" if self.dropped else self.held
        self.held = ""
        return out


class PromptAgent:
    """Tool-calling prompt engine. Implements the :class:`~superdialog.Agent`
    protocol, plus :meth:`stream`, :meth:`greet`, :meth:`recover` and
    :meth:`correct_last_reply`.

    Args:
        prompt: The system prompt, sent as plain text on every request.
        llm: A model URI (resolved with ``resolve_llm``) or an ``LLMProvider``.
        python_tools: Tool implementations, ``async fn(args, state)``. ``state``
            is always ``None`` here; the signature matches the playbook
            engine's ``PythonToolFn`` so one tool serves both.
        tool_schemas: Tool schemas by name. Only tools with both an
            implementation and a schema are offered to the model.
        system_extras: Called per request; its system messages follow the
            prompt. Keeps the prompt byte-stable (cacheable) while per-request
            facts such as today's date stay current. With a ``memory``,
            :attr:`turn_no` already counts the turn when :meth:`stream` calls it.
        hooks: Optional observation hooks.
        closing_round_tools: Offer the tools (with ``tool_choice="none"``) on
            the closing round. Pass ``False`` for a backend that ignores
            ``tool_choice`` (self-hosted vLLM, SGLang).
        ends_call: ``(tool name, result) -> bool``: True when that result ends
            the conversation (a successful hang-up). The turn then stops
            instead of asking the model for another round.
        memory: Optional :class:`~superdialog.TurnMemory`, asked once per caller
            turn. Load only documents you trust: this model also picks the tools.
        memory_timeout: Longest wait for a lookup, in seconds. After it the
            agent replies without passages.
    """

    #: Bound on tool rounds in one turn. After the last one, a single closing
    #: round runs with ``tool_choice="none"`` so the results become words.
    MAX_TOOL_ROUNDS = 5
    #: Longest tool result kept in history. The turn that called the tool
    #: still sees the whole result; later turns see this much.
    TOOL_HISTORY_CHARS = 4000
    #: Longest tool result quoted in an interrupted-tool note.
    INTERRUPTED_TOOL_NOTE_CHARS = 300

    #: Asks for an opening line. Scaffolding, never recorded in history.
    OPENING_CUE = (
        "The call has just connected and you speak first. Greet the caller in "
        "one short sentence, in character. Do not mention this instruction."
    )
    #: Asks for a reply with no caller turn, after the host corrected the last
    #: one. Scaffolding, never recorded.
    RECOVERY_CUE = (
        "The caller has not spoken again. Continue the call now, following the "
        "system note above. Do not mention this instruction."
    )

    def __init__(
        self,
        prompt: str,
        llm: str | LLMProvider,
        *,
        python_tools: dict[str, PythonToolFn] | None = None,
        tool_schemas: dict[str, dict[str, Any]] | None = None,
        system_extras: Callable[[], list[dict[str, Any]]] | None = None,
        hooks: PromptHooks | None = None,
        closing_round_tools: bool = True,
        ends_call: Callable[[str, str], bool] | None = None,
        memory: TurnMemory | None = None,
        memory_timeout: float = 0.5,
    ) -> None:
        self._prompt = prompt
        self._provider: LLMProvider = resolve_llm(llm) if isinstance(llm, str) else llm
        self._system_extras = system_extras
        self.hooks = hooks or PromptHooks()
        self._closing_round_tools = closing_round_tools
        self._ends_call = ends_call
        self._memory = memory
        self._memory_timeout = memory_timeout
        #: The last lookup's block, which :meth:`recover` sends again.
        self._last_passages = ""
        self._python_tools: dict[str, Any] = dict(python_tools or {})
        schemas = tool_schemas or {}
        self._tools_payload = [
            _as_chat_tool(schemas[name])
            for name in self._python_tools
            if name in schemas
        ]
        self._messages: list[dict[str, Any]] = []
        self._chat_ctx = ChatContext(items=[])
        self._turn_no = 0
        self._reset_turn_state()

    # ---- public surface ---------------------------------------------------

    @property
    def prompt(self) -> str:
        """The system prompt as sent."""
        return self._prompt

    @property
    def tools_payload(self) -> list[dict[str, Any]]:
        """The ``tools`` option sent with each request (empty when none)."""
        return list(self._tools_payload)

    @property
    def messages(self) -> list[dict[str, Any]]:
        """The model's history (after the system messages), tool rounds included."""
        return self._messages

    @property
    def turn_no(self) -> int:
        """Number of turns (including recoveries) started so far."""
        return self._turn_no

    @property
    def chat_ctx(self) -> ChatContext:
        """The transcript: user and assistant messages, plus system notes."""
        return self._chat_ctx

    def load_chat_ctx(self, ctx: ChatContext) -> None:
        """Replace the transcript and rebuild the model's history from it."""
        self._chat_ctx = ctx
        self._messages = [
            {"role": m.role, "content": m.content} for m in getattr(ctx, "items", [])
        ]

    def assist(self, text: str) -> None:
        """Add a system message to history; the next request carries it."""
        self._messages.append({"role": "system", "content": text})

    def request_messages(
        self, text: str, *, directive: str | None = None, passages: str = ""
    ) -> list[dict[str, Any]]:
        """The messages :meth:`stream` sends for ``text``, in order: the prompt,
        ``system_extras()``, history, ``passages`` and ``directive`` (if any), the
        user message.
        """
        return [
            *self._system_messages(),
            *self._messages,
            *_system(passages, directive),
            {"role": "user", "content": text},
        ]

    async def turn(
        self,
        text: str,
        *,
        stream: bool = False,
        directive: str | None = None,
    ) -> TurnResult | AsyncIterator[StreamChunk]:
        """Agent-protocol turn: a :class:`TurnResult`, or a chunk stream."""
        if stream:
            return self._chunks(text, directive)
        parts = [c async for c in self.stream(text, directive=directive)]
        return TurnResult(text="".join(parts))

    async def stream(
        self, text: str, *, directive: str | None = None
    ) -> AsyncIterator[str]:
        """Reply to ``text``, yielding text (and :data:`ROUND_BREAK` markers).

        ``directive``, when given, is a system message placed just before the
        user message for this request only; it is never kept in history.

        Closing this generator early (a barge-in) records the user message and
        only the text already yielded. Recording runs synchronously in
        ``finally``, because an ``await`` under ``GeneratorExit`` raises.
        """
        # With no memory the request is built before the turn counts:
        # system_extras may raise, and may read turn_no.
        messages = (
            self.request_messages(text, directive=directive)
            if self._memory is None
            else []
        )
        spoken: list[str] = []
        self._turn_no += 1
        self._reset_turn_state()
        finished = False
        try:
            if self._memory is not None:
                # In here so a barge-in during the lookup records the user message.
                said = [*self._messages, {"role": "user", "content": text}]
                query = build_query(
                    (m["role"], _content_text(m.get("content"))) for m in said
                )
                passages = await self._look_up(query)
                messages = self.request_messages(
                    text, directive=directive, passages=passages
                )
            # aclosing: closing this generator must close the inner one now, so
            # its finally (the partial reply, on_round_end) runs here and not
            # whenever the garbage collector gets to it.
            async with aclosing(self._rounds(messages, spoken)) as rounds:
                async for chunk in rounds:
                    yield chunk
            finished = True
        finally:
            self._record_turn(text, spoken)
            if not finished:
                self._note_interrupted_tools()

    async def greet(self) -> AsyncIterator[str]:
        """Generate an opening line with no caller turn.

        The request carries the system prompt, ``system_extras`` and the
        system-role context already in history (caller facts), then what the
        memory gives for a greeting (if anything), then the cue. The greeting is
        recorded as an assistant message; the cue is not.
        """
        passages = await self._look_up(MemoryQuery(kind="greeting"))
        context = [m for m in self._messages if m.get("role") == "system"]
        messages = [
            *self._system_messages(),
            *context,
            *_system(passages),
            {"role": "user", "content": self.OPENING_CUE},
        ]
        async with aclosing(self._cued_reply(messages)) as chunks:
            async for chunk in chunks:
                yield chunk

    async def recover(self) -> AsyncIterator[str]:
        """One extra reply with no caller turn, over the full history.

        Use after :meth:`correct_last_reply` so the model acts on the note it
        left. Yields like :meth:`stream`; counts as a turn. Reuses the last
        lookup's passages, placed before the last user message: the cue's "system
        note above" must be the host's.
        """
        self._turn_no += 1
        last_user = max(self._last_user_index(), 0)
        messages = [
            *self._system_messages(),
            *self._messages[:last_user],
            *_system(self._last_passages),
            *self._messages[last_user:],
            {"role": "user", "content": self.RECOVERY_CUE},
        ]
        async with aclosing(self._cued_reply(messages)) as chunks:
            async for chunk in chunks:
                yield chunk

    def correct_last_reply(self, spoken: str, note: str = "") -> None:
        """Make the last reply in history what the listener actually heard.

        Replaces the text of the last reply since the most recent user message
        with ``spoken``, clears the text of that turn's tool-requesting rounds
        (it is part of ``spoken`` when it was heard), updates the transcript's
        last assistant message, and adds ``note`` as a system message.
        """
        last_user = self._last_user_index()
        replies = [
            m for m in self._messages[last_user + 1 :] if m.get("role") == "assistant"
        ]
        for m in replies:
            if m.get("tool_calls"):
                m["content"] = None
        finals = [m for m in replies if not m.get("tool_calls")]
        if finals:
            finals[-1]["content"] = spoken
        elif spoken:
            self._messages.append({"role": "assistant", "content": spoken})
        items = self._chat_ctx.items
        for i in range(len(items) - 1, -1, -1):
            if items[i].role == "assistant":
                items[i] = ChatMessage(role="assistant", content=spoken)
                break
        if note:
            self._messages.append({"role": "system", "content": note})

    # ---- engine -----------------------------------------------------------

    def _reset_turn_state(self) -> None:
        #: Tools run this turn, as ``(name, result)``, in order.
        self._turn_tools: list[tuple[str, str]] = []
        #: This turn's tool traffic: each round's request, then its results.
        self._turn_trace: list[dict[str, Any]] = []
        #: How many of this turn's rounds are in ``_turn_trace``.
        self._turn_traced_rounds = 0

    def _last_user_index(self) -> int:
        """Where the most recent user message is in history, or -1."""
        return max(
            (i for i, m in enumerate(self._messages) if m.get("role") == "user"),
            default=-1,
        )

    def _system_messages(self) -> list[dict[str, Any]]:
        extras = self._system_extras() if self._system_extras is not None else []
        return [{"role": "system", "content": self._prompt}, *extras]

    async def _look_up(self, query: MemoryQuery) -> str:
        """The memory's block for ``query``, or "" when there is nothing to send."""
        if self._memory is None:
            return ""
        # Kept if the wait is interrupted: recover() must not use an older turn's
        # passages, nor let the model guess at a question nobody looked up.
        self._last_passages = passages_block(MemoryResult(complete=False))
        result = await recall_safely(self._memory, query, self._memory_timeout)
        self._last_passages = passages_block(result)
        return self._last_passages

    async def _chunks(
        self, text: str, directive: str | None
    ) -> AsyncIterator[StreamChunk]:
        async with aclosing(self.stream(text, directive=directive)) as parts:
            async for part in parts:
                if part:
                    yield StreamChunk(text=part)
        yield StreamChunk(text="", done=True)

    async def _cued_reply(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        """Rounds for a reply no caller turn asked for; the cue is not recorded."""
        spoken: list[str] = []
        self._reset_turn_state()
        finished = False
        try:
            async with aclosing(self._rounds(messages, spoken)) as rounds:
                async for chunk in rounds:
                    yield chunk
            finished = True
        finally:
            trace, final = self._commit_turn_messages(spoken)
            self._messages.extend(trace)
            if final:
                self._messages.append({"role": "assistant", "content": final})
            reply = _joined(spoken)
            if reply:
                self._chat_ctx.items.append(
                    ChatMessage(role="assistant", content=reply)
                )
            if not finished:
                self._note_interrupted_tools()

    async def _rounds(
        self, messages: list[dict[str, Any]], spoken: list[str]
    ) -> AsyncIterator[str]:
        """The tool-round loop. Appends each round's reply to ``spoken``."""
        for round_idx in range(self.MAX_TOOL_ROUNDS + 1):
            closing = round_idx == self.MAX_TOOL_ROUNDS
            opts = self._round_opts(closing)
            speech = _SpeechOnly() if closing else None
            info = RoundInfo(turn=self._turn_no, round=round_idx + 1)
            deltas: list[dict[str, Any]] = []
            parts: list[str] = []
            usage: dict[str, Any] | None = None
            error: BaseException | None = None
            calls: list[dict[str, Any]] = []
            started = time.perf_counter()
            first_token_at: float | None = None
            self._fire("on_round_start", info)
            try:
                async for chunk in self._provider.stream(messages, **opts):
                    self._fire("on_activity")
                    if getattr(chunk, "usage", None):
                        usage = chunk.usage
                    delta = getattr(chunk, "tool_call_delta", None)
                    if delta:
                        deltas.append(delta)
                    text = chunk.text
                    if speech is not None:
                        text = speech.feed(text or "")
                    if not text:
                        continue
                    first_token_at = first_token_at or self._first_token(info)
                    parts.append(text)
                    yield text
                if speech is not None and (tail := speech.flush()):
                    first_token_at = first_token_at or self._first_token(info)
                    parts.append(tail)
                    yield tail
            except Exception as exc:
                error = exc
                raise
            finally:
                # Synchronous only: this runs under GeneratorExit on a barge-in.
                calls = _merge_tool_deltas(deltas)
                spoken.append("".join(parts))
                self._fire(
                    "on_round_end",
                    RoundRecord(
                        turn=info.turn,
                        round=info.round,
                        messages=list(messages),
                        started=started,
                        first_token_at=first_token_at,
                        ended=time.perf_counter(),
                        usage=usage,
                        tool_calls=[dict(c) for c in calls],
                        error=error,
                        model=str(getattr(self._provider, "model", "") or ""),
                    ),
                )
            if speech is not None and speech.dropped:
                _log.warning(
                    "[prompt-agent] turn %s: closing round wrote a tool call as "
                    "text; not spoken: %r",
                    info.turn,
                    speech.dropped,
                )
            if closing:
                self._warn_closing_round(info.turn, "".join(parts), calls)
                return
            if not calls:
                return
            for call in calls:
                call["name"] = self._tool_name(call["name"])
            reply = "".join(parts)
            if reply.strip():
                # Let the host speak this round's words before the tools run.
                yield ROUND_BREAK
            request = _tool_request(reply, calls)
            messages.append(request)
            self._turn_trace.append(request)
            self._turn_traced_rounds += 1
            ended = False
            for i, call in enumerate(calls):
                name = str(call.get("name") or "")
                self._fire("on_tool_start", name)
                try:
                    content = await self._run_tool(call)
                finally:
                    self._fire("on_tool_end", name)
                self._turn_tools.append((name, content))
                tool_id = call["id"] or f"call_{i}"
                messages.append(
                    {"role": "tool", "tool_call_id": tool_id, "content": content}
                )
                self._turn_trace.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_id,
                        "content": self._history_tool_content(content),
                    }
                )
                ended = ended or (
                    self._ends_call is not None and self._ends_call(name, content)
                )
            if ended:
                _log.info(
                    "[prompt-agent] turn %s: call ended; no further rounds", info.turn
                )
                return

    def _round_opts(self, closing: bool) -> dict[str, Any]:
        """One round's provider options.

        No ``stream`` flag: every provider's ``stream()`` sets its own, and one
        passed through leaked into the empty-stream retry's ``complete()``. A
        hosted API enforces ``tool_choice="none"``, so the closing round keeps
        the tools and the cached prompt prefix. A self-hosted vLLM or SGLang
        route does not: the model still wrote a call, the server dropped it,
        and the round came back empty. ``closing_round_tools=False`` offers
        such a route no tools on that one round.
        """
        if not self._tools_payload:
            return {}
        if not closing:
            return {"tools": self._tools_payload}
        if not self._closing_round_tools:
            return {}
        return {"tools": self._tools_payload, "tool_choice": "none"}

    def _first_token(self, info: RoundInfo) -> float:
        self._fire("on_first_token", info)
        return time.perf_counter()

    def _warn_closing_round(
        self, turn: int, reply: str, calls: list[dict[str, Any]]
    ) -> None:
        """Log what the closing round got wrong. Nothing is made up to say."""
        if calls:
            _log.warning(
                "[prompt-agent] turn %s: closing round still asked for %s; not run",
                turn,
                [c.get("name") for c in calls],
            )
        if not reply.strip():
            _log.warning(
                "[prompt-agent] turn %s: closing round returned no text; "
                "nothing more is spoken this turn",
                turn,
            )

    @staticmethod
    def _tool_key(name: str) -> str:
        """A tool name reduced to what a model can vary: case, spaces, ``-``/``_``."""
        return name.strip().lower().replace("-", "_")

    def _tool_name(self, name: str) -> str:
        """The registered tool ``name`` means.

        Models write ``action-home-serviceability``, ``Get_Docs`` or `` get_docs ``
        for a tool registered as ``action_home_serviceability`` / ``get_docs``;
        each such call used to be answered "unknown tool", and the model then
        answered without the tool. A name matches on its key (stripped,
        lower-cased, ``-`` as ``_``). The exact name always wins; an unmatched
        name is returned as is, and reported unknown.
        """
        if name in self._python_tools:
            return name
        key = self._tool_key(name)
        for registered in self._python_tools:
            if self._tool_key(registered) == key:
                _log.info("[prompt-agent] tool %r called as %r", registered, name)
                return registered
        return name

    async def _run_tool(self, call: dict[str, Any]) -> str:
        """Run one tool call; return its result as tool-message content.

        Never raises: an unknown tool, bad arguments or a raising tool become
        an error result the model can answer, not a dead turn.
        """
        name = call["name"]
        fn = self._python_tools.get(name)
        if fn is None:
            _log.warning("[prompt-agent] model called unknown tool %r", name)
            return json.dumps({"status": "error", "message": f"unknown tool {name}"})
        try:
            args = json.loads(call["arguments"] or "{}")
        except ValueError:
            args = {}
        if not isinstance(args, dict):
            args = {}
        try:
            result = await fn(args, None)
        except Exception as exc:  # noqa: BLE001 — a tool must not end the turn
            _log.warning("[prompt-agent] tool %s raised: %s", name, exc)
            return json.dumps({"status": "error", "message": str(exc)})
        _log.info("[prompt-agent] tool %s(%s) -> %s", name, args, result)
        return result if isinstance(result, str) else json.dumps(result, default=str)

    def _history_tool_content(self, content: str) -> str:
        limit = self.TOOL_HISTORY_CHARS
        if len(content) <= limit:
            return content
        return content[:limit] + f"... [truncated, {len(content) - limit} more chars]"

    def _commit_turn_messages(
        self, spoken: list[str]
    ) -> tuple[list[dict[str, Any]], str]:
        """This turn's tool traffic for history, and the reply spoken after it.

        A round cut off before all its results returned is dropped: an
        assistant ``tool_calls`` message without every result is rejected by
        providers. Its spoken text moves to the final reply.
        """
        trace = list(self._turn_trace)
        traced = self._turn_traced_rounds
        last = max(
            (i for i, m in enumerate(trace) if m.get("role") == "assistant"),
            default=None,
        )
        if last is not None:
            wanted = len(trace[last].get("tool_calls") or [])
            got = sum(1 for m in trace[last + 1 :] if m.get("role") == "tool")
            if got < wanted:
                trace = trace[:last]
                traced -= 1
        return trace, _joined(spoken[traced:])

    def _record_turn(self, text: str, spoken: list[str]) -> None:
        """Commit one exchange: tool rounds to history, user/assistant to both."""
        trace, final = self._commit_turn_messages(spoken)
        self._messages.append({"role": "user", "content": text})
        self._messages.extend(trace)
        if final or not trace:
            # After a tool round with nothing spoken (end_call, say) the round
            # itself is the assistant's turn; an empty message adds nothing.
            self._messages.append({"role": "assistant", "content": final})
        reply = _joined(spoken)
        self._chat_ctx.items.extend(
            [
                ChatMessage(role="user", content=text),
                ChatMessage(role="assistant", content=reply),
            ]
        )
        if self._memory is not None:
            remember_safely(self._memory, text, reply)

    def _note_interrupted_tools(self) -> None:
        """Add a note for each tool that ran in a round history left out.

        Only the last round can be dropped, and ``_turn_tools`` lines up with
        the trace's tool messages, so tools past the committed count are
        exactly the ones the next turn would not see — and might run again.
        """
        trace, _ = self._commit_turn_messages([])
        committed = sum(1 for m in trace if m.get("role") == "tool")
        for name, content in self._turn_tools[committed:]:
            snippet = content[: self.INTERRUPTED_TOOL_NOTE_CHARS]
            note = (
                f'The tool "{name}" already ran during your last reply, which the '
                f"caller cut short, and returned: {snippet}. The caller may not have "
                "heard the outcome: do not run it again; tell them the result if it "
                "is still relevant."
            )
            self._messages.append({"role": "system", "content": note})
            self._chat_ctx.items.append(ChatMessage(role="system", content=note))
        self._turn_tools = []

    def _fire(self, name: str, *args: Any) -> None:
        hook = getattr(self.hooks, name, None)
        if hook is None:
            return
        try:
            hook(*args)
        except Exception as exc:  # noqa: BLE001 — telemetry must not break a turn
            _log.warning("[prompt-agent] hook %s failed: %s", name, exc)


__all__ = ["ROUND_BREAK", "PromptAgent", "PromptHooks", "RoundInfo", "RoundRecord"]
