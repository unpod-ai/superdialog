"""Hosted decision models: TypeSafe Jev and Google Gemini Decision.

Same surface as :class:`superdialog.llm.decision.DecisionClient` (``choice`` /
``noul`` / ``mode`` / ``min_prob`` / ``warmup``), so ``TypedDecider`` and
``DecisionCriteriaJudge`` take either one. Both hosted APIs share one request
shape: a ``state`` (Gemini: ``input``) plus a map of keyed, typed questions; each
answer comes back under its key with a probability.

Everything sent is masked here, in the client (:func:`mask`): the state and the
question's instructions, for emails, long numbers and the personal details a caller
passes as ``known``. A name the caller says for the first time is still sent. An
option's description is sent as it is, so a choice is refused when masking would change
one; an id masking would change is sent as ``option_<n>``.

Wire format, as documented (Gemini's was confirmed live in Dec 2026):

* Jev: ``POST https://api.us.typesafe.ai/v1/systemone`` (processed only in the
  United States), ``Authorization: Bearer``, model ``jev-1.16.0``.
* Gemini: ``POST https://generativelanguage.googleapis.com/v1beta/decisions``,
  ``x-goog-api-key``, model ``gemini-decision-2``.

Neither API extracts values from text, so ``supports_extract`` is False: callers
leave any step that collects free-form details to the LLM, and a ``choice`` that
asks for fields anyway raises :class:`DecisionError` before any request.

Answers map onto :class:`Decision` like this:

* ``choice`` -> ``branch`` = the chosen key, ``prob`` = ``probabilities[choice]``.
  An answer without a usable probability is an error, never a sure answer.
* ``noul`` -> ``branch`` = ``"true"`` when P(yes) >= 0.5 else ``"false"``,
  ``prob`` = ``max(p, 1 - p)``. Never ``"unknown"``: a near-0.5 answer has a
  near-0.5 ``prob`` and the ``min_prob`` gate already hands it to the LLM.

Config (env, see :meth:`DecisionsApiClient.from_env`):
    DECISION_ROUTER_BACKEND   ``jev`` | ``gemini`` (``vllm``/unset = DecisionClient)
    TYPESAFE_API_KEY / GEMINI_API_KEY   required, for the chosen backend
    DECISION_ROUTER_MODE      ``shadow`` (default here) | ``primary`` | ``off``
    DECISION_ROUTER_TIMEOUT / _MIN_PROB / _MAX_STATE_CHARS  as DecisionClient
    DECISION_ROUTER_URL / _MODEL / _API_KEY belong to the self-hosted router and
    are ignored, so its leftovers never receive a hosted key or a transcript.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from ..observability.observer import redact_slots
from .decision import (
    _BREAKER_COOLDOWN_S,
    _BREAKER_FAILS,
    HTTP_LIMITS,
    _DEFAULT_MAX_STATE_CHARS,
    Decision,
    DecisionError,
    Mode,
    Option,
    clip_state,
    unique_id,
)

logger = logging.getLogger(__name__)

Backend = Literal["jev", "gemini"]

_QUESTION_KEY = "decision"


@dataclass(frozen=True)
class _Dialect:
    url: str
    model: str  # pinned: probabilities shift between model versions
    state_key: str
    key_env: str
    usd_per_mtok: float  # published input price; output is free on both

    def headers(self, api_key: str) -> dict[str, str]:
        if self.state_key == "input":  # Gemini API
            return {"x-goog-api-key": api_key}
        return {"Authorization": f"Bearer {api_key}"}


DIALECTS: dict[str, _Dialect] = {
    "jev": _Dialect(
        url="https://api.us.typesafe.ai/v1/systemone",
        model="jev-1.16.0",
        state_key="state",
        key_env="TYPESAFE_API_KEY",
        usd_per_mtok=0.0462,  # 0.042 x 1.1 for the US endpoint
    ),
    "gemini": _Dialect(
        url="https://generativelanguage.googleapis.com/v1beta/decisions",
        model="gemini-decision-2",
        state_key="input",
        key_env="GEMINI_API_KEY",
        usd_per_mtok=0.10,
    ),
}

_SHARED: dict[tuple[Any, ...], DecisionsApiClient] = {}

# Lengths are bounded so a long unbroken string cannot stall the call.
_EMAIL = re.compile(r"[^\s@\"']{1,64}@[^\s@\"']{1,255}\.\w+")
# Four or more digits in a row, as said on a call: "01234 56789", "९८७६", "nine eight
# double seven", "nau aath saat ek". "10:30" and "5 October" stay readable.
# ponytail: digit words in English and Hindi only; add a language when it goes live.
_DIGIT = r"(?:\d|(?<!\w)(?:{})(?!\w))".format(
    "zero|oh|one|two|three|four|five|six|seven|eight|nine|double|triple"
    "|shunya|ek|do|teen|char|chaar|panch|paanch|che|chhe|saat|aath|nau"
    "|शून्य|जीरो|ज़ीरो|एक|दो|तीन|चार|पांच|पाँच|छह|छः|सात|आठ|नौ|डबल|ट्रिपल"
)
_LONG_NUMBER = re.compile(rf"{_DIGIT}(?:[\s,.()+/-]*{_DIGIT}){{3,}}", re.IGNORECASE)


def mask_numbers(text: str) -> str:
    """Replace emails and numbers of four or more digits."""
    return _LONG_NUMBER.sub("[number]", _EMAIL.sub("[email]", text))


def _is_personal(key: str) -> bool:
    return redact_slots({key: "x"})[key] != "x"


def _personal(data: Any, key: str = "") -> Iterator[tuple[str, str]]:
    """Every personal detail in ``data``, by the rule that keeps them out of traces."""
    if isinstance(data, dict):
        inside = _is_personal(key)
        for k, v in data.items():
            yield from _personal(v, key if inside else str(k))
    elif isinstance(data, (list, tuple)):
        for v in data:
            yield from _personal(v, key)
    elif data not in (None, "") and _is_personal(key):
        yield key, str(data).strip()


def mask_details(text: str, known: dict[str, Any]) -> str:
    """Replace personal details already in ``known`` with their key, "[name]".

    Which keys are personal is :func:`redact_slots`'s rule; add more with
    ``SUPERDIALOG_REDACT_FIELDS``. Each word of a name is replaced too.
    """
    found: dict[str, str] = {}
    for key, value in _personal(known):
        words = value.split() if "name" in key.lower() else []
        # As written in JSON too: a quote or a backslash would hide the value.
        escaped = json.dumps(value, ensure_ascii=False)[1:-1]
        for part in [value, escaped, *(w for w in words if len(w) > 2)]:
            if len(part) > 1:
                found.setdefault(part.casefold(), key)
    if not found:
        return text
    longest_first = sorted(found, key=len, reverse=True)
    return re.sub(
        rf"(?<!\w)(?:{'|'.join(map(re.escape, longest_first))})(?!\w)",
        lambda m: f"[{found.get(m[0].casefold(), 'hidden')}]",
        text,
        flags=re.IGNORECASE,
    )


def mask(text: str, known: Mapping[str, Any] | None = None) -> str:
    """``text`` as a hosted service may see it: details in ``known``, then numbers."""
    return mask_numbers(mask_details(text, dict(known or {})))


def _probability(value: Any) -> float:
    """``value`` as a probability. Missing, non-numeric, NaN or out of range raises."""
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0.0 <= value <= 1.0
    ):
        return float(value)
    raise DecisionError(f"answer has no usable probability ({type(value).__name__})")


class DecisionsApiClient:
    supports_extract = False
    external = True

    def __init__(
        self,
        backend: Backend,
        api_key: str,
        url: str | None = None,
        model: str | None = None,
        timeout: float = 1.5,
        mode: Mode = "shadow",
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
        # Shadow unless asked otherwise: a backend and a key alone must not put a
        # hosted model in control of live calls.
        mode = os.environ.get("DECISION_ROUTER_MODE", "shadow").strip().lower()
        if backend not in DIALECTS or mode == "off":
            return None
        try:
            if mode not in ("primary", "shadow"):
                raise ValueError(
                    f"DECISION_ROUTER_MODE must be primary|shadow|off, got {mode!r}"
                )
            key_env = DIALECTS[backend].key_env
            key = os.environ.get(key_env, "").strip()
            if not key:
                raise ValueError(f"{key_env} is required for backend {backend}")
            timeout = float(os.environ.get("DECISION_ROUTER_TIMEOUT", "1.5"))
            min_prob = float(os.environ.get("DECISION_ROUTER_MIN_PROB", "0.6"))
            max_chars = int(
                os.environ.get(
                    "DECISION_ROUTER_MAX_STATE_CHARS", str(_DEFAULT_MAX_STATE_CHARS)
                )
            )
        except ValueError as exc:
            logger.error("[decision] disabled, bad config: %s", exc)
            return None
        shared_key = (backend, key, timeout, mode, min_prob, max_chars)
        if shared_key not in _SHARED:
            client = cls(
                backend,  # type: ignore[arg-type]
                key,
                timeout=timeout,
                mode=mode,  # type: ignore[arg-type]
                min_prob=min_prob,
                max_state_chars=max_chars,
            )
            _SHARED[shared_key] = client
            logger.info(
                "[decision] router ON backend=%s mode=%s model=%s min_prob=%s",
                backend,
                mode,
                client.model,
                client.min_prob,
            )
            ignored = [
                k
                for k in ("DECISION_ROUTER_URL", "DECISION_ROUTER_MODEL")
                if os.environ.get(k, "").strip()
            ]
            if ignored:
                logger.warning(
                    "[decision] %s ignored: only the vllm backend uses it",
                    " and ".join(ignored),
                )
        return _SHARED[shared_key]

    @property
    def model(self) -> str:
        return self._model

    @property
    def usd_per_mtok(self) -> float:
        return self._dialect.usd_per_mtok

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
        *,
        known: Mapping[str, Any] | None = None,
    ) -> Decision:
        ids = [o.id for o in options]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate option ids: {ids}")
        if extract:
            # Before any request: not a backend failure, so the breaker stays shut.
            raise DecisionError(f"{self.backend} cannot extract fields")
        if any(mask(o.description, known) != o.description for o in options):
            # Before any request too: masked, an option no longer says which one it
            # is. The caller's LLM decides instead.
            raise DecisionError("an option holds a detail that is masked")
        # An id the mask would change, such as a booking number, is never sent: it
        # goes as option_<n> and is read back.
        names = {
            o.id: o.id
            if mask(o.id, known) == o.id
            else unique_id(f"option_{n}", set(ids))
            for n, o in enumerate(options, 1)
        }
        answer = await self._ask(
            state,
            {
                "type": "choice",
                "instructions": question,
                "criteria": {names[o.id]: o.description for o in options},
            },
            known,
        )
        sent = answer.get("choice")
        ids_by_name = {name: id_ for id_, name in names.items()}
        if not isinstance(sent, str) or sent not in ids_by_name:
            raise DecisionError(
                f"branch {sent!r} not among options {list(ids_by_name)}"
            )
        probs = answer.get("probabilities")
        prob = _probability(probs.get(sent) if isinstance(probs, dict) else None)
        return Decision(branch=ids_by_name[sent], prob=prob)

    async def noul(
        self, state: str, statement: str, *, known: Mapping[str, Any] | None = None
    ) -> Decision:
        answer = await self._ask(
            state, {"type": "noul", "instructions": statement}, known
        )
        p = _probability(answer.get("noul"))
        return Decision(branch="true" if p >= 0.5 else "false", prob=max(p, 1.0 - p))

    def _client(self) -> httpx.AsyncClient:
        if self._fixed_http is not None:
            return self._fixed_http
        loop = asyncio.get_running_loop()
        if self._http is None or self._http_loop is not loop:
            self._http = httpx.AsyncClient(timeout=self._timeout, limits=HTTP_LIMITS)
            self._http_loop = loop
        return self._http

    async def _ask(
        self,
        state: str,
        question: dict[str, Any],
        known: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send one question and return its answer, behind the circuit breaker."""
        if time.monotonic() < self._open_until:
            raise DecisionError("circuit open")
        # Masked before clipping, which could cut a phone number in two.
        text = clip_state(mask(state, known), self.max_state_chars)
        question = {**question, "instructions": mask(question["instructions"], known)}
        body = {
            "model": self._model,
            self._dialect.state_key: text,
            "questions": {_QUESTION_KEY: question},
        }
        try:
            answer = await self._call(question["type"], body)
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
        return answer

    async def _call(self, task: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            async with asyncio.timeout(self._timeout):
                resp = await self._client().post(
                    self._url, json=body, headers=self._headers
                )
            resp.raise_for_status()
            data = resp.json()
            answer = data["answers"][_QUESTION_KEY]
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
        usage = data.get("usage")
        self.last_usage = usage if isinstance(usage, dict) else {}
        if not isinstance(answer, dict):
            raise DecisionError(f"{self.backend} {task}: answer is not an object")
        if answer.get("type") == "refusal":
            raise DecisionError(f"{self.backend} {task} refused")
        return answer
