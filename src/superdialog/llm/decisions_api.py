"""Hosted decision models: TypeSafe Jev and Google Gemini Decision.

Same surface as :class:`superdialog.llm.decision.DecisionClient` (``choice`` /
``noul`` / ``mode`` / ``min_prob`` / ``warmup``), so ``TypedDecider`` and
``DecisionCriteriaJudge`` take either one unchanged. Both hosted APIs share one
request shape: a ``state`` (Gemini: ``input``) plus a map of keyed, typed
questions; each answer comes back under its key with a probability. Nothing is
generated, so there are no prefill, stop-token or logprob tricks here.

Wire format, as documented (re-check against the provider before going live):

* Jev, via OpenRouter: ``POST https://openrouter.ai/api/v1/decisions``,
  ``Authorization: Bearer``, model ``typesafe/jev-1.14``. Question types used:
  ``noul``, ``choice``, ``extract_text`` / ``extract_number`` /
  ``multi_extract_text``. Extract answers carry ``value`` and ``span``.
* Gemini: ``POST https://generativelanguage.googleapis.com/v1beta/decisions``,
  ``x-goog-api-key``, model ``gemini-decision-2``. Question types used:
  ``noul``, ``choice``. Gemini has no extraction questions, so a ``choice``
  that asks for fields raises :class:`DecisionError` before any request and the
  LLM decides that turn (see :attr:`DecisionsApiClient.supports_extract`).

Answers map onto :class:`Decision` like this:

* ``choice`` -> ``branch`` = the chosen key, ``prob`` = its probability
  (``probabilities[choice]``, else ``confidence``, else 1.0).
* ``noul`` -> ``branch`` = ``"true"`` when P(yes) >= 0.5 else ``"false"``,
  ``prob`` = ``max(p, 1 - p)``. Never ``"unknown"``: a near-0.5 answer has a
  near-0.5 ``prob`` and the ``min_prob`` gate already hands it to the LLM.

Config (env, see :meth:`DecisionsApiClient.from_env`):
    DECISION_ROUTER_BACKEND   ``jev`` | ``gemini`` (``vllm``/unset = DecisionClient)
    DECISION_ROUTER_API_KEY   required
    DECISION_ROUTER_URL       optional, overrides the documented endpoint
    DECISION_ROUTER_MODEL     optional, overrides the default model id
    DECISION_ROUTER_TIMEOUT / _MODE / _MIN_PROB / _MAX_STATE_CHARS  as DecisionClient
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from .decision import (
    _BREAKER_COOLDOWN_S,
    _BREAKER_FAILS,
    _DEFAULT_MAX_STATE_CHARS,
    Decision,
    DecisionError,
    Mode,
    Option,
    clip_state,
)

logger = logging.getLogger(__name__)

Backend = Literal["jev", "gemini"]

_SPAN = "__span"
_DECISION_KEY = "decision"
_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Hosted APIs answer field values as spoken; the descriptions the decider writes
# already ask for YYYY-MM-DD / HH:MM, and Director._coerce_slot rejects bad ones.
_EXTRACT_TYPE = {
    "integer": "extract_number",
    "number": "extract_number",
    "list": "multi_extract_text",
    "array": "multi_extract_text",
}


@dataclass(frozen=True)
class _Dialect:
    url: str
    model: str
    state_key: str
    supports_extract: bool
    usd_per_mtok: float  # published input price; output is free on both

    def headers(self, api_key: str) -> dict[str, str]:
        if self.state_key == "input":  # Gemini API
            return {"x-goog-api-key": api_key}
        return {"Authorization": f"Bearer {api_key}"}


DIALECTS: dict[str, _Dialect] = {
    "jev": _Dialect(
        url="https://openrouter.ai/api/v1/decisions",
        model="typesafe/jev-1.14",
        state_key="state",
        supports_extract=True,
        usd_per_mtok=0.042,
    ),
    "gemini": _Dialect(
        url="https://generativelanguage.googleapis.com/v1beta/decisions",
        model="gemini-decision-2",
        state_key="input",
        supports_extract=False,
        usd_per_mtok=0.10,
    ),
}

_SHARED: dict[tuple[Any, ...], DecisionsApiClient] = {}


def _extract_question(key: str, spec: dict[str, str]) -> dict[str, Any]:
    kind = _EXTRACT_TYPE.get(str(spec.get("type", "string")), "extract_text")
    q: dict[str, Any] = {
        "type": kind,
        "instructions": spec.get("description") or key,
    }
    if kind == "extract_number" and spec.get("type") == "integer":
        q["integer"] = True
    return q


def _prob(answer: dict[str, Any], key: str) -> float:
    probs = answer.get("probabilities")
    if isinstance(probs, dict) and isinstance(probs.get(key), (int, float)):
        return float(probs[key])
    conf = answer.get("confidence")
    return float(conf) if isinstance(conf, (int, float)) else 1.0


class DecisionsApiClient:
    def __init__(
        self,
        backend: Backend,
        api_key: str,
        url: str | None = None,
        model: str | None = None,
        timeout: float = 1.5,
        mode: Mode = "primary",
        min_prob: float = 0.6,
        max_state_chars: int = _DEFAULT_MAX_STATE_CHARS,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if backend not in DIALECTS:
            raise ValueError(f"unknown decision backend {backend!r}")
        d = DIALECTS[backend]
        self.backend: Backend = backend
        self._dialect = d
        self._url = url or d.url
        self._model = model or d.model
        self._headers = d.headers(api_key)
        self._timeout = timeout
        self.mode: Mode = mode
        self.min_prob = min_prob
        self.max_state_chars = max_state_chars
        self._fixed_http = client
        self._http: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None
        self._fails = 0
        self._open_until = 0.0
        # Last call's usage block (tokens / cost), for the replay harness.
        self.last_usage: dict[str, Any] = {}

    @classmethod
    def from_env(cls) -> DecisionsApiClient | None:
        """Shared client from env; None when off or misconfigured (never raises)."""
        backend = os.environ.get("DECISION_ROUTER_BACKEND", "").strip().lower()
        mode = os.environ.get("DECISION_ROUTER_MODE", "primary").strip().lower()
        if backend not in DIALECTS or mode == "off":
            return None
        try:
            if mode not in ("primary", "shadow"):
                raise ValueError(
                    f"DECISION_ROUTER_MODE must be primary|shadow|off, got {mode!r}"
                )
            key = os.environ.get("DECISION_ROUTER_API_KEY", "").strip()
            if not key:
                raise ValueError(
                    f"DECISION_ROUTER_API_KEY is required for backend {backend}"
                )
            args = (
                backend,
                key,
                os.environ.get("DECISION_ROUTER_URL", "").strip() or None,
                os.environ.get("DECISION_ROUTER_MODEL", "").strip() or None,
                float(os.environ.get("DECISION_ROUTER_TIMEOUT", "1.5")),
                mode,
                float(os.environ.get("DECISION_ROUTER_MIN_PROB", "0.6")),
                int(
                    os.environ.get(
                        "DECISION_ROUTER_MAX_STATE_CHARS", str(_DEFAULT_MAX_STATE_CHARS)
                    )
                ),
            )
        except ValueError as exc:
            logger.error("[decision] disabled, bad config: %s", exc)
            return None
        if args not in _SHARED:
            client = cls(*args)  # type: ignore[arg-type]
            _SHARED[args] = client
            logger.info(
                "[decision] router ON backend=%s mode=%s model=%s host=%s min_prob=%s",
                backend,
                mode,
                client.model,
                httpx.URL(client._url).host,
                args[6],
            )
        return _SHARED[args]

    @property
    def model(self) -> str:
        return self._model

    @property
    def usd_per_mtok(self) -> float:
        return self._dialect.usd_per_mtok

    @property
    def supports_extract(self) -> bool:
        return self._dialect.supports_extract

    async def warmup(self) -> None:
        """Open the connection pool off the speech path. Never raises."""
        try:
            await self.noul("user: hello", "The user greeted the assistant.")
        except Exception:
            logger.debug("[decision] warmup failed", exc_info=True)

    async def choice(
        self,
        state: str,
        question: str,
        options: list[Option],
        extract: dict[str, dict[str, str]] | None = None,
    ) -> Decision:
        ids = [o.id for o in options]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate option ids: {ids}")
        if extract and not self.supports_extract:
            # Before any request: not a backend failure, so the breaker stays shut.
            raise DecisionError(f"{self.backend} cannot extract fields")
        questions: dict[str, Any] = {
            _DECISION_KEY: {
                "type": "choice",
                "instructions": question,
                "criteria": {o.id: o.description for o in options},
            }
        }
        # Jev returns the caller's words as ``span`` on every extract answer, so
        # a ``<key>__span`` field whose base is also asked costs no question.
        field_keys: dict[str, str] = {}
        for i, (key, spec) in enumerate((extract or {}).items()):
            if key.endswith(_SPAN) and key[: -len(_SPAN)] in extract:  # type: ignore[operator]
                continue
            qkey = f"f{i}"
            field_keys[qkey] = key
            questions[qkey] = _extract_question(key, spec)
        answers = await self._ask("choice", state, questions)
        ans = answers.get(_DECISION_KEY) or {}
        branch = ans.get("choice")
        if not isinstance(branch, str) or branch not in ids:
            raise DecisionError(f"branch {branch!r} not among options {ids}")
        extracted: dict[str, Any] = {}
        for qkey, key in field_keys.items():
            a = answers.get(qkey)
            if not isinstance(a, dict) or a.get("type") == "refusal":
                raise DecisionError(f"no answer for field {key}")
            extracted[key] = a.get("value")
            span_key = key + _SPAN
            if extract and span_key in extract:
                span = a.get("span")
                extracted[span_key] = span if isinstance(span, str) else None
        return Decision(branch=branch, prob=_prob(ans, branch), extracted=extracted)

    async def noul(self, state: str, statement: str) -> Decision:
        answers = await self._ask(
            "noul", state, {_DECISION_KEY: {"type": "noul", "instructions": statement}}
        )
        p = (answers.get(_DECISION_KEY) or {}).get("noul")
        if not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
            raise DecisionError(f"noul answer {p!r} is not a probability")
        return Decision(branch="true" if p >= 0.5 else "false", prob=max(p, 1.0 - p))

    def _client(self) -> httpx.AsyncClient:
        if self._fixed_http is not None:
            return self._fixed_http
        loop = asyncio.get_running_loop()
        if self._http is None or self._http_loop is not loop:
            self._http = httpx.AsyncClient(timeout=self._timeout)
            self._http_loop = loop
        return self._http

    def body(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
        for key in questions:
            assert _KEY_RE.match(key), key  # our own keys, never caller text
        return {
            "model": self._model,
            self._dialect.state_key: clip_state(state, self.max_state_chars),
            "questions": questions,
        }

    async def _ask(
        self, task: str, state: str, questions: dict[str, Any]
    ) -> dict[str, Any]:
        if time.monotonic() < self._open_until:
            raise DecisionError("circuit open")
        try:
            answers = await self._call(task, self.body(state, questions))
        except Exception:
            self._fails += 1
            if self._fails >= _BREAKER_FAILS:
                self._open_until = time.monotonic() + _BREAKER_COOLDOWN_S
                logger.warning(
                    "[decision] %d failures, skipping %s for %.0fs",
                    self._fails,
                    self.backend,
                    _BREAKER_COOLDOWN_S,
                )
            raise
        self._fails = 0
        return answers

    async def _call(self, task: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            async with asyncio.timeout(self._timeout):
                resp = await self._client().post(
                    self._url, json=body, headers=self._headers
                )
            resp.raise_for_status()
            data = resp.json()
            answers = data["answers"]
        except TimeoutError as exc:
            raise DecisionError(
                f"{self.backend} {task} timed out after {self._timeout}s"
            ) from exc
        except httpx.HTTPStatusError as exc:
            # Status only: error bodies can echo the request (caller text).
            raise DecisionError(
                f"{self.backend} {task} HTTP {exc.response.status_code}"
            ) from None
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
            raise DecisionError(
                f"{self.backend} {task} failed: {type(exc).__name__}"
            ) from None
        if not isinstance(answers, dict):
            raise DecisionError(f"{self.backend} {task}: answers is not an object")
        usage = data.get("usage") if isinstance(data, dict) else None
        self.last_usage = usage if isinstance(usage, dict) else {}
        if (answers.get(_DECISION_KEY) or {}).get("type") == "refusal":
            raise DecisionError(f"{self.backend} {task} refused")
        return answers
