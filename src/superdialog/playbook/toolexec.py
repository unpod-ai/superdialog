"""Execute ToolSpecs: template rendering, run_once/when policies, env_updates.

Tool templates render over {slots, env, results}. Unlike the Talker renderer,
env IS visible here: tools run Director-side and their output is never shown
to the Talker. Templates still come from playbook artifacts, so rendering is
sandboxed and template errors degrade to a failed ToolResultEvent.

Retry amplification ceiling: a pathological step can chain the author-level
pipeline RetrySpec (<=11 rounds) x middleware replay (<=3 executions/step) x
transport retries (<=3 attempts) = up to ~99 HTTP attempts. Acceptable without
an extra cap because transport retries fire only on connection-level exceptions
(a dead host fails fast) and timeouts are never retried.

An irreversible tool is sent once per set of its ``requires`` values. A request
that may have gone through is never repeated, by any of the three.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from collections import defaultdict
from collections.abc import Collection, Mapping
from contextlib import contextmanager
from typing import Any, Awaitable, Callable, Iterator, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import anyio
from jinja2 import TemplateError, Undefined
from jinja2.sandbox import SandboxedEnvironment

from ._canon import canonical_json
from ._ssrf import validate_url
from .events import (
    EnvWriteEvent,
    Event,
    Request,
    SlotWriteEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from .expr import ExprError, evaluate
from .models import SAFE_HTTP_METHODS, SlotSpec, ToolSpec
from .state import ConversationState, matching, sent_key

HttpFn = Callable[..., Awaitable[tuple[int, Any]]]

_log = logging.getLogger(__name__)

# Per-tool timeout is clamped at execute time (not on the model) so a persisted
# playbook with an out-of-range `timeout:` still loads and merely runs clamped.
_MIN_TIMEOUT_S = 0.1
_MAX_TIMEOUT_S = 300.0

# Transport retry: raised connection-level exceptions only (see execute()); the
# author-level pipeline RetrySpec sits above this, so we never retry a non-2xx
# status here. Two retries, exponential backoff + small jitter.
_TRANSPORT_RETRIES = 2
_RETRY_BASE_S = 0.5

# Tool responses fold into ConversationState and serialize into every traversal
# export, so an unbounded body is a memory/log blowout. Capped in the production
# HTTP callable (httpx_http), enforced during the streamed read.
_MAX_RESPONSE_BYTES = 1 * 1024 * 1024  # 1 MiB

# Sandboxed: tool templates are playbook artifacts (optimizer-generated), so
# attribute-walking SSTI payloads must be blocked, not executed.
_jinja = SandboxedEnvironment(undefined=Undefined, autoescape=False)


def _backoff(attempt: int) -> float:
    """Exponential backoff (capped 5s) + up to 60ms jitter, per attempt (0-based)."""
    base = min(_RETRY_BASE_S * (2**attempt), 5.0)
    return base + random.uniform(0, 0.06)


def _is_timeout(exc: BaseException) -> bool:
    """True for a request timeout (terminal — retrying only multiplies the wait).

    Name-tolerant so it catches ``httpx.TimeoutException`` (which does NOT
    subclass the builtin ``TimeoutError``) without importing httpx here — the
    HTTP callable is injected, so the concrete exception type is host-defined.
    """
    return isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__


#: Exceptions raised before a request goes out, by name: see ``_is_timeout``.
_NOT_SENT = {
    "ConnectError",
    "ConnectTimeout",
    "PoolTimeout",
    "ConnectionRefusedError",
    "ClientConnectorError",
    "gaierror",
    "InvalidURL",
    "UnsupportedProtocol",
    "LocalProtocolError",
    "UnicodeEncodeError",
}
#: Connections lost under way, in httpx, aiohttp, requests and urllib3.
_LOST = {
    "TransportError",
    "ClientConnectionError",
    "ClientPayloadError",
    "ConnectionError",
    "ChunkedEncodingError",
    "ProtocolError",
}


def _names(exc: BaseException) -> set[str]:
    return {c.__name__ for c in type(exc).__mro__}


def _status(exc: BaseException) -> int:
    """The HTTP status an httpx, requests or aiohttp exception carries, or 0."""
    for source in (getattr(exc, "response", None), exc):
        for name in ("status_code", "status"):
            status = getattr(source, name, None)
            if isinstance(status, int):
                return status
    return 0


def _may_have_sent(exc: BaseException) -> bool:
    """False only when the request certainly never left."""
    return _NOT_SENT.isdisjoint(_names(exc))


_CASTS: dict[str, Callable[[Any], Any]] = {
    "int": int,
    "float": float,
    "bool": lambda v: str(v).lower() in ("1", "true", "yes"),
    "str": str,
}


class PythonToolFn(Protocol):
    async def __call__(self, args: dict[str, Any], state: ConversationState) -> Any: ...


def _template_ns(state: ConversationState) -> dict[str, Any]:
    return {
        "slots": {k: v.value for k, v in state.slots.items()},
        "env": dict(state.env),
        "results": {
            k: {"ok": r.ok, "status": r.status, "data": r.data, "error": r.error}
            for k, r in state.tool_results.items()
        },
        # Attempt count per tool id; mirrors render.template_namespace so a
        # url/body template and its guidance see the same signal. A tool
        # skipped by its own `when:` guard leaves no ToolResultEvent, so
        # `results` alone cannot tell "returned nothing" from "never ran".
        "calls": defaultdict(int, state.tool_call_counts),
    }


def _render(template: str, ns: dict[str, Any]) -> str:
    return _jinja.from_string(template).render(**ns)


def _render_args(body: dict[str, Any], ns: dict[str, Any]) -> dict[str, Any]:
    """A python tool's args from its ``body``: strings render, others pass as-is.

    A value that renders empty is LEFT OUT rather than sent as "": the tool can
    then tell "not known yet" from a real value and refuse with a clear
    "missing X" instead of acting on an empty string. Nested dicts and lists
    render the same way, so a body can build structured args.
    """

    def one(value: Any) -> Any:
        if isinstance(value, str):
            return _render(value, ns).strip()
        if isinstance(value, dict):
            return {k: v for k, v in ((k, one(v)) for k, v in value.items()) if v != ""}
        if isinstance(value, list):
            return [v for v in (one(v) for v in value) if v != ""]
        return value

    out = one(body)
    return out if isinstance(out, dict) else {}


_SECRET_KEY_RE = re.compile(
    r"secret|token|password|passwd|api[_-]?key|auth|credential|bearer|jwt"
    r"|signature|private[_-]?key|access[_-]?key|otp|pin",
    re.IGNORECASE,
)


def _redact(value: Any, key: str | None = None) -> Any:
    """Mask secret-like keys (recursively) before event-log recording."""
    if key is not None and _SECRET_KEY_RE.search(key):
        return "***"
    if isinstance(value, dict):
        return {k: _redact(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def _redact_url(url: str) -> str:
    """Strip userinfo and mask secret-like query params before recording."""
    parts = urlsplit(url)
    netloc = parts.netloc.rsplit("@", 1)[-1]  # drop user:pass@ if present
    query = urlencode(
        [
            (k, "***" if _SECRET_KEY_RE.search(k) else v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
        ],
        safe="*",  # keep the mask literal, not %2A%2A%2A
    )
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def _dig(data: Any, path: str) -> Any:
    cur = data
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.lstrip("-").isdigit():
            idx = int(part)
            cur = cur[idx] if -len(cur) <= idx < len(cur) else None
        else:
            return None
    return cur


def coerce_args(args: dict[str, Any], specs: dict[str, SlotSpec]) -> dict[str, Any]:
    """Cast incoming arg values to their declared SlotSpec types."""
    out = dict(args)
    for key, spec in specs.items():
        if key in out and spec.type in _CASTS:
            out[key] = _CASTS[spec.type](out[key])
    return out


def _field_update_events(spec: ToolSpec, data: Any) -> list[Event]:
    """``env_updates``/``slot_updates`` events for a successful ``data`` payload.

    Shared by both the ``type: http`` and ``type: python`` execution paths —
    a python tool that never sets either mapping is unaffected (empty dicts,
    empty return), so this is purely additive: a python tool can now
    deterministically resolve a slot/env value (e.g. picking a candidate id
    out of data it already fetched) without needing a second, redundant
    tool call whose only purpose was to get onto the http path that used to
    be the only place these updates applied.
    """
    events: list[Event] = []
    for env_key, path in spec.env_updates.items():
        value = _dig(data, path)
        if value is not None:
            events.append(EnvWriteEvent(key=env_key, value=str(value)))
        else:
            # Path missed the response shape (e.g. `data.x` against a
            # flat body). env stays unset and downstream tools render
            # an empty header/arg — silently. Surface it.
            _log.warning(
                "[tool] ⚠ %s env_updates '%s': path '%s' not found "
                "in response — env unset",
                spec.id,
                env_key,
                path,
            )
    # slot_updates: write a resolved value straight into a slot (e.g. a
    # name->id lookup the Director can't resolve itself). Applied to the
    # log at pipeline end (state is an event-fold), so downstream nodes
    # read the fresh value; NOT folded mid-pipeline (see pipeline._refold)
    # so a later step in the same pipeline should read it from env, not
    # the slot. Status confirmed: a tool resolution is authoritative.
    for slot_key, path in spec.slot_updates.items():
        value = _dig(data, path)
        if value is not None:
            events.append(
                SlotWriteEvent(key=slot_key, value=value, status="confirmed", by="tool")
            )
        else:
            _log.warning(
                "[tool] ⚠ %s slot_updates '%s': path '%s' not found "
                "in response — slot unset",
                spec.id,
                slot_key,
                path,
            )
    return events


def _idempotency_key(spec: ToolSpec, url: str, body: Any, undone: int = 0) -> str:
    """Deterministic idempotency key for a side-effecting tool call.

    Keyed on the tool id + rendered request (method, url, body) so a retried or
    middleware-replayed call — the same logical operation — reuses the key and
    is de-duplicated server-side, while a materially different request gets a
    different key. Headers are excluded so a refreshed auth token (401 →
    refresh → replay) keeps the same key. canonical_json emits byte-identical
    output to the json.dumps call it replaced, so keys are stable across
    deploys.

    ``undone`` is how often this request was done and then undone. To book the
    same again after a cancellation is a new operation: with the old key the
    server would answer with the cancelled booking.
    """
    request = [spec.id, spec.method.upper(), url, body]
    payload = canonical_json([*request, undone] if undone else request)
    return hashlib.sha256(payload.encode()).hexdigest()


def details_of(spec: ToolSpec, state: ConversationState) -> dict[str, Any] | None:
    """What an irreversible ``spec`` would be sent with now; None for others."""
    if spec.tier != "irreversible" or not spec.requires:
        return None
    return {k: s.value if (s := state.slots.get(k)) else None for k in spec.requires}


def skips(spec: ToolSpec, state: ConversationState) -> bool:
    """True when run_once/when policies mean ``spec`` would not run now."""
    if (
        spec.run_once
        and state.tool_call_counts.get(spec.id, 0) > 0
        and details_of(spec, state) is None  # else see ``ToolExecutor._earlier``
    ):
        return True
    if not spec.when:
        return False
    try:
        return not evaluate(spec.when, state)
    except ExprError:
        return True


class ToolExecutor:
    """Run a ToolSpec against state and return the events to append."""

    def __init__(
        self,
        http: HttpFn,
        python_tools: dict[str, PythonToolFn] | None = None,
        *,
        allow_private_hosts: bool = False,
        cancel_tools: Collection[str] = (),
        tied: Mapping[str, list[str]] | None = None,
        cancelled_by: Mapping[str, str] | None = None,
    ) -> None:
        self._http = http
        self._cancel_tools = cancel_tools  # they cancel an irreversible request
        self._tied = tied or {}  # tools that cancel or can be cancelled -> details
        self._cancelled_by = cancelled_by or {}  # tool -> the one that cancels it
        self._python_tools = python_tools or {}
        # Strict by default: block private/loopback/metadata targets in rendered
        # tool URLs. Local-dev hosts hitting localhost mocks opt out.
        self._allow_private_hosts = allow_private_hosts
        self._sending: set[str] = set()  # irreversible requests under way
        # Those cut off by a cancelled run, for the caller to log.
        self.cut_off: list[Event] = []

    @contextmanager
    def _send(self, spec: ToolSpec, key: str, events: list[Event]) -> Iterator[None]:
        """Mark an irreversible request, whose call is in ``events``, as under
        way. Cut off, it (or the cancellation of one) may have gone through."""
        if not key and spec.id not in self._cancel_tools:
            yield
            return
        self._sending.add(key)
        try:
            yield
        except Exception:
            raise  # the caller sees to it
        except BaseException:
            unknown = ToolResultEvent(
                tool=spec.id,
                store_as=spec.store_response_as,
                ok=False,
                error="cut off while being sent",
                unknown=True,
            )
            self.cut_off += [*events, unknown]
            raise
        finally:
            self._sending.discard(key)

    def _request(
        self, spec: ToolSpec, url: str, body: Any, state: ConversationState, run: str
    ) -> Request | None:
        """What tells ``state.requests`` which booking this is, or cancels."""
        if spec.id not in self._tied:
            return None
        slots = state.slots
        about = {d: slots[d].value if d in slots else None for d in self._tied[spec.id]}
        key = _idempotency_key(spec, url, body)
        was = state.requests.get(key)
        n = was.n if was else 0
        if was and was.stands and not spec.compensate:
            # The same cancellation, by a name or number, but for another booking:
            # these details, booked since (not by a pipeline that does both, run
            # once more), or, if it was surely done, others than it was about.
            now, done = sent_key("", about), list(state.requests.values())
            n += any(
                r.stands
                and self._cancelled_by.get(r.tool) == spec.id
                and sent_key("", {d: about.get(d) for d in r.about})
                == sent_key("", r.about)
                and not (run and run == r.run == was.run)
                for r in done[done.index(was) + 1 :]
            ) or (was.sure and sent_key("", was.about) != now)
        return Request(key=key, about=about, run=run, n=n)

    def _earlier(self, spec: ToolSpec, state: ConversationState) -> list[Event]:
        """The outcome of an irreversible ``spec`` that must not be sent now:
        these details already were, or it may only be sent ``run_once``."""
        details = details_of(spec, state)
        if details is None:
            return []
        key = sent_key(spec.id, details)
        ok, unknown, status, data, error = False, False, None, None, None
        if (was := state.sent.get(key)) is not None:
            ok, unknown, status = was.ok, was.unknown, was.status
            data, error = was.data, was.error
        elif key in self._sending:
            unknown, error = True, "already being sent"
        elif spec.run_once and state.tool_call_counts.get(spec.id, 0) > 0:
            status = state.failed_tools.get(spec.id)
            error = "run_once: already sent"
        else:
            return []
        result = ToolResultEvent(
            tool=spec.id,
            store_as=spec.store_response_as,
            ok=ok,
            status=status,
            data=data,
            error=error,
            unknown=unknown,
            reused=True,
        )
        return [result, *(_field_update_events(spec, data) if ok else [])]

    async def execute(
        self,
        spec: ToolSpec,
        state: ConversationState,
        args: dict[str, Any] | None = None,
        run: str = "",
    ) -> list[Event]:
        """Execute ``spec``; returns [] when run_once/when policies skip it.

        An irreversible tool that already went out with the same ``requires``
        values is not sent again: its earlier result is returned.
        """
        if skips(spec, state):
            return []
        if earlier := self._earlier(spec, state):
            return earlier
        details = details_of(spec, state)
        key = sent_key(spec.id, details) if details is not None else ""
        linked = spec.compensate or spec.id in self._cancel_tools
        tracked = details is not None or linked
        matches = matching(state.sent, state.slots, spec) if tracked else None
        if args and spec.args:
            try:
                args = coerce_args(args, spec.args)
            except (TypeError, ValueError) as exc:
                return [
                    ToolCallEvent(tool=spec.id, args=args or {}),
                    ToolResultEvent(
                        tool=spec.id,
                        store_as=spec.store_response_as,
                        ok=False,
                        error=f"bad args: {exc}",
                    ),
                ]
        ns = _template_ns(state)
        events: list[Event] = []
        if spec.type == "python":
            # A python tool run from on_enter or a pipeline step gets no args
            # from its caller, so its `body` (the same Jinja over slots / env /
            # results an http tool's body uses) supplies them. Without this a
            # host-registered tool that needs input (a PIN, a date) was always
            # called with {} -- it could only ever be a no-input tool.
            if not args and spec.body:
                try:
                    args = _render_args(spec.body, ns)
                except TemplateError as exc:
                    return [
                        ToolCallEvent(tool=spec.id, args={}),
                        ToolResultEvent(
                            tool=spec.id,
                            store_as=spec.store_response_as,
                            ok=False,
                            error=f"template error: {exc}",
                        ),
                    ]
                if spec.args:
                    try:
                        args = coerce_args(args, spec.args)
                    except (TypeError, ValueError) as exc:
                        return [
                            ToolCallEvent(tool=spec.id, args=args),
                            ToolResultEvent(
                                tool=spec.id,
                                store_as=spec.store_response_as,
                                ok=False,
                                error=f"bad args: {exc}",
                            ),
                        ]
            fn = self._python_tools.get(spec.id)
            if fn is None:
                return [
                    ToolCallEvent(tool=spec.id, args=args or {}),
                    ToolResultEvent(
                        tool=spec.id,
                        store_as=spec.store_response_as,
                        ok=False,
                        error=f"python tool not registered: {spec.id}",
                    ),
                ]
            events.append(
                ToolCallEvent(
                    tool=spec.id,
                    args=args or {},
                    details=details,
                    matches=matches,
                    request=self._request(spec, "", args, state, run),
                )
            )
            try:
                with self._send(spec, key, events):
                    data = await fn(args or {}, state)
                events.append(
                    ToolResultEvent(
                        tool=spec.id,
                        store_as=spec.store_response_as,
                        ok=True,
                        data=data,
                    )
                )
                events.extend(_field_update_events(spec, data))
            except Exception as exc:  # tool failure is data, not a crash
                events.append(
                    ToolResultEvent(
                        tool=spec.id,
                        store_as=spec.store_response_as,
                        ok=False,
                        error=f"{type(exc).__name__}: {exc}",
                        # Any other exception is the tool saying it failed.
                        unknown=spec.tier == "irreversible"
                        and (
                            _is_timeout(exc)
                            or not _LOST.isdisjoint(_names(exc))
                            or _status(exc) >= 500
                        )
                        and _may_have_sent(exc),
                    )
                )
            return events

        try:
            url = _render(spec.url, ns)
            headers = {k: _render(v, ns) for k, v in spec.headers.items()}
            body: Any = {
                k: _render(v, ns) if isinstance(v, str) else v
                for k, v in spec.body.items()
            } or None
        except TemplateError as exc:
            # Bad template (authoring typo or sandbox SecurityError) must not
            # crash the Director: record the attempt and a failed result.
            return [
                ToolCallEvent(tool=spec.id, args=args or {}),
                ToolResultEvent(
                    tool=spec.id,
                    store_as=spec.store_response_as,
                    ok=False,
                    error=f"template error: {exc}",
                ),
            ]
        # SSRF guard on the RENDERED url — the host may have arrived via
        # {{ env.X }} / {{ slots.Y }}, so validating spec.url would be bypassable.
        try:
            validate_url(url, allow_private_hosts=self._allow_private_hosts)
        except ValueError as exc:
            return [
                ToolCallEvent(tool=spec.id, args={"url": _redact_url(url)}),
                ToolResultEvent(
                    tool=spec.id,
                    store_as=spec.store_response_as,
                    ok=False,
                    error=str(exc),
                ),
            ]
        # A compiler '_template' body is one whole Jinja-in-JSON document:
        # the rendered text IS the request body, so parse it into the real
        # structure (posting {"_template": "..."} literally would hand the
        # API a string instead of fields).
        if (
            isinstance(body, dict)
            and set(spec.body) == {"_template"}
            and isinstance(body.get("_template"), str)
        ):
            try:
                body = json.loads(body["_template"])
            except ValueError:
                return [
                    ToolCallEvent(tool=spec.id, args=args or {}),
                    ToolResultEvent(
                        tool=spec.id,
                        store_as=spec.store_response_as,
                        ok=False,
                        error="template body not valid JSON",
                    ),
                ]
        # Record a redacted url/body in the event log; the real url and body
        # still go to http. EnvWriteEvent values stay raw: env is never
        # rendered to the Talker, and export-time redaction is a later-task
        # concern.
        redacted_url = _redact_url(url)
        redacted_body = _redact(body or {})
        request = self._request(spec, url, body, state, run)
        events.append(
            ToolCallEvent(
                request=request,
                tool=spec.id,
                args={"url": redacted_url, "body": redacted_body},
                details=details,
                matches=matches,
            )
        )
        # Idempotency: a retried or middleware-replayed side-effecting call is
        # the same logical operation, so give it a stable key the server can
        # de-dupe on (POST/PATCH/DELETE/PUT). An author-supplied key wins.
        if spec.method.upper() not in SAFE_HTTP_METHODS and not any(
            h.lower() == "idempotency-key" for h in headers
        ):
            undone = request.n if request else 0
            headers["Idempotency-Key"] = _idempotency_key(spec, url, body, undone)
        # Request trace uses the REDACTED url/body — the raw ones may carry
        # secrets in query params or body fields (and this line is captured by
        # the prod log pipeline, not just a dev terminal).
        _log.info(
            "[tool] → %s %s %s%s",
            spec.id,
            spec.method,
            redacted_url,
            f" body={redacted_body}" if body else "",
        )
        timeout = max(_MIN_TIMEOUT_S, min(spec.timeout, _MAX_TIMEOUT_S))
        # Transport retry: only RAISED transport exceptions (conn reset, DNS blip,
        # TLS) are retried. Timeouts and the >1MB ValueError from the HTTP callable
        # are terminal. A non-2xx status is RETURNED, not raised, so it stays
        # single-shot — the author owns it via pipeline `on:` branches. headers
        # (incl. the Idempotency-Key) were computed once above, so every retry
        # sends the byte-identical request and reuses the same key.
        # An irreversible tool is retried only if the request never left.
        irreversible = spec.tier == "irreversible"
        status, data = 0, None
        last_exc: Exception | None = None
        left = False  # it may have reached the server
        with self._send(spec, key, events):
            for attempt in range(_TRANSPORT_RETRIES + 1):
                try:
                    status, data = await self._http(
                        method=spec.method,
                        url=url,
                        headers=headers,
                        body=body,
                        timeout=timeout,
                    )
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    left = left or _may_have_sent(exc)
                    terminal = (
                        _is_timeout(exc)
                        or isinstance(exc, ValueError)
                        or (irreversible and _may_have_sent(exc))
                    )
                    if terminal or attempt == _TRANSPORT_RETRIES:
                        break
                    _log.warning(
                        "[tool] retry %s attempt %d: %s",
                        spec.id,
                        attempt + 1,
                        type(exc).__name__,
                    )
                    await anyio.sleep(_backoff(attempt))
        if last_exc is not None:
            if not left:  # nothing to undo
                events[-1] = events[-1].model_copy(update={"request": None})
            # Exception text can embed the full request URL incl. query secrets;
            # log only the type at WARNING, full detail at DEBUG.
            _log.warning("[tool] ✗ %s %s", spec.id, type(last_exc).__name__)
            _log.debug("[tool] ✗ %s detail", spec.id, exc_info=last_exc)
            events.append(
                ToolResultEvent(
                    tool=spec.id,
                    store_as=spec.store_response_as,
                    ok=False,
                    error=f"{type(last_exc).__name__}: {last_exc}",
                    unknown=irreversible and _may_have_sent(last_exc),
                )
            )
            return events
        ok = 200 <= status < 300
        # Response body can hold freshly-minted access tokens (auth-refresh
        # tools) and customer PII; redact before logging.
        _log.info(
            "[tool] ← %s %s %s →%s %s",
            spec.id,
            status,
            "ok" if ok else "FAIL",
            spec.store_response_as or "-",
            str(_redact(data))[:300],
        )
        result = ToolResultEvent(
            tool=spec.id,
            store_as=spec.store_response_as,
            ok=ok,
            status=status,
            data=data,
            error=None if ok else str(data),
            unknown=irreversible and (status >= 500 or status < 100),
        )
        events.append(result)
        if ok:
            events.extend(_field_update_events(spec, data))
        return events


#: One shared AsyncClient, built lazily, never closed — so an HTTPS tool call
#: does not pay a fresh TCP+TLS handshake every time. Used only when the
#: caller injects no ``client`` (see httpx_http).
_client: "Any | None" = None


def _get_client() -> Any:
    global _client
    import httpx

    if _client is None:
        _client = httpx.AsyncClient()
    return _client


async def httpx_http(
    *,
    method: str,
    url: str,
    headers: dict[str, str],
    body: Any,
    timeout: float,
    client: Any | None = None,
) -> tuple[int, Any]:
    """Production HTTP callable backed by an httpx ``AsyncClient``.

    ``client`` lets the host own egress policy: bind its own client (e.g. one
    whose transport refuses internal addresses at connect time) with
    ``functools.partial(httpx_http, client=guarded)`` and pass that as
    ``http=``. The host owns that client's lifetime. ``None`` uses the shared
    module client, which only has ``validate_url``'s text check in front of it.

    Caps the response at 1 MiB: a content-length precheck plus a byte count
    during the streamed read (so a chunked hostile body can't OOM before the
    check runs). A breach raises ``ValueError`` — the executor turns that into a
    failed ToolResultEvent and does NOT retry it (an oversized body stays
    oversized). JSON is returned parsed; non-JSON as ``{"text": ...}``.
    """
    client = client if client is not None else _get_client()
    async with client.stream(
        method, url, headers=headers, json=body, timeout=timeout
    ) as resp:
        declared = resp.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > _MAX_RESPONSE_BYTES:
            raise ValueError(f"response too large: {declared} bytes (>1MiB cap)")
        buf = bytearray()
        async for chunk in resp.aiter_bytes():
            buf.extend(chunk)
            if len(buf) > _MAX_RESPONSE_BYTES:
                raise ValueError("response too large (>1MiB cap)")
    try:
        return resp.status_code, json.loads(bytes(buf))
    except ValueError:
        return resp.status_code, {"text": bytes(buf).decode(errors="replace")}
