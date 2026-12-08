"""Run a superdialog playbook in-process as a VoiceEnv agent.

The only voiceenv module allowed to import ``superdialog.playbook`` (see
``tests/voiceenv/test_boundary.py``): it translates the playbook runtime's
EventLog into EpisodeEvents and wires the runtime's HTTP tools to the world.
"""

import hashlib
import re
from pathlib import Path
from typing import Any

from superdialog.eval.endpoints.in_process import InProcessPlaybook
from superdialog.playbook.eval.models import CorpusSpec, PersonaSpec
from superdialog.playbook.events import (
    AdvanceEvent,
    DegradedEvent,
    Event,
    SessionEndEvent,
    SlotWriteEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from superdialog.playbook.models import Playbook

from ..spec import EpisodeSpec
from ..transports import AgentEvent
from ..world import World


def translate(event: Event) -> AgentEvent | None:
    """Map one playbook event to ``(actor, kind, payload)``, or ``None``.

    Utterances are skipped: the transport logs both sides of the
    conversation itself, so translating them would log each line twice.
    """
    match event:
        case ToolCallEvent():
            return "agent", "tool_call", {"tool": event.tool, "args": event.args}
        case ToolResultEvent():
            return (
                "tool",
                "tool_result",
                {
                    "tool": event.tool,
                    "ok": event.ok,
                    "status": event.status,
                    "data": event.data,
                    "error": event.error,
                },
            )
        case AdvanceEvent():
            return (
                "agent",
                "advance",
                {
                    "from": event.from_checkpoint,
                    "to": event.to_checkpoint,
                    "rule": event.rule,
                },
            )
        case SlotWriteEvent():
            return (
                "agent",
                "slot_write",
                {
                    "key": event.key,
                    "value": event.value,
                    "status": event.status,
                    "entity": event.entity,
                },
            )
        case DegradedEvent():
            return (
                "agent",
                "degraded",
                {
                    "component": event.component,
                    "detail": event.detail,
                },
            )
        case SessionEndEvent():
            return "agent", "session_end", {"outcome": event.outcome}
    return None


class PlaybookEndpoint(InProcessPlaybook):
    """``InProcessPlaybook`` that reports its runtime events to the transport.

    ``drain_events`` returns, translated, every playbook event appended since
    the previous drain.
    """

    def __init__(self, playbook_path: str, **kwargs: Any) -> None:
        self._seen = 0
        super().__init__(playbook_path, **kwargs)

    def drain_events(self) -> list[AgentEvent]:
        """Translated playbook events since the last drain, in log order."""
        log = getattr(self._machine, "event_log", None)
        if log is None:
            return []
        fresh = log.events[self._seen :]
        self._seen = len(log.events)
        return [t for e in fresh if (t := translate(e)) is not None]

    def reset(self) -> None:
        """Rebuild the machine and forget the drained position."""
        super().reset()
        self._seen = 0


def yaml_fingerprint(text: str) -> str:
    """16-hex sha256 of the YAML, the same key supervoice's eval store uses."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def check_ref(ref: str, playbook_path: str | Path) -> None:
    """Fail when a ``<id>@<fingerprint>`` ref doesn't match the YAML on disk.

    A ref without ``@`` (or ending ``@*``) is unpinned and always matches.
    """
    _, _, pinned = ref.partition("@")
    if not pinned or pinned == "*":
        return
    actual = yaml_fingerprint(Path(playbook_path).read_text(encoding="utf-8"))
    if actual != pinned:
        raise ValueError(
            f"agent.ref {ref!r} is pinned to {pinned} but {playbook_path} is "
            f"{actual}; update the spec or check out the pinned playbook"
        )


def playbook_endpoint(
    playbook_path: str | Path,
    *,
    agent_model: str,
    world: World | None = None,
    director_model: str | None = None,
    talker_model: str | None = None,
) -> PlaybookEndpoint:
    """A playbook endpoint whose HTTP tools hit ``world`` when one is given."""
    return PlaybookEndpoint(
        str(playbook_path),
        agent_model=agent_model,
        director_model=director_model,
        talker_model=talker_model,
        http=world.http if world is not None else None,
    )


def playbook_tools(playbook_path: str | Path) -> list[dict[str, Any]]:
    """The playbook's declared tools, shaped for the judges.

    ``tool_type`` is EVA's split: ``read`` for reversible tools, ``write``
    for anything with a side effect (the playbook's own rewind tiering).
    """
    playbook = Playbook.load(str(playbook_path))
    return [
        {
            "name": t.id,
            "type": t.type,
            "method": t.method.upper(),
            "url": t.url,
            "arguments": sorted(t.args),
            "tool_type": "read" if t.effective_tier == "reversible" else "write",
        }
        for t in playbook.tools
    ]


#: Budget for a converted persona; corpus personas carry turns, not time.
CORPUS_MAX_DURATION_S = 300.0


def specs_from_corpus(
    corpus: CorpusSpec,
    *,
    playbook_ref: str,
    clock: str,
    language: str = "English",
    trials: int = 3,
) -> list[EpisodeSpec]:
    """Turn a ``CorpusSpec``'s personas into grade-C ``voiceenv/v1`` specs.

    Each persona becomes one adaptive-caller scenario: its goal, traits,
    opening, topics (as must-have criteria) and ground-truth slots (as
    facts). Edge scenarios are not converted: each starts mid-flow at a
    checkpoint, which a spec that starts at the greeting cannot reach.
    Specs are validated here, so a bad corpus fails before anything is
    written. Add a world and oracles by hand to make them gradeable.
    """
    base = _slug(playbook_ref.partition("@")[0])
    return [
        _persona_spec(
            p, f"{base}.{_slug(p.name)}", playbook_ref, clock, language, trials
        )
        for p in corpus.persona_tests
    ]


def _persona_spec(
    persona: PersonaSpec,
    spec_id: str,
    playbook_ref: str,
    clock: str,
    language: str,
    trials: int,
) -> EpisodeSpec:
    seed = int(hashlib.sha256(spec_id.encode()).hexdigest()[:8], 16)
    return EpisodeSpec.model_validate(
        {
            "schema": "voiceenv/v1",
            "id": spec_id,
            "seed": seed,
            "clock": clock,
            "agent": {"kind": "playbook", "ref": playbook_ref},
            "user": {
                "goal": persona.goal,
                "decision_tree": {
                    "must_have_criteria": persona.topics,
                    "resolution_condition": (
                        f"The agent has fully handled your goal: {persona.goal}"
                    ),
                    "failure_condition": (
                        "The agent cannot handle your goal, or tries to end "
                        "the call before it is handled."
                    ),
                },
                "facts": persona.ground_truth_slots,
                "persona": {"behavior": persona.traits, "language": language},
                "opening": persona.opening,
            },
            "world": {"tools": "none"},
            "transport": "text",
            "budgets": {
                "max_turns": persona.max_turns,
                "max_duration_s": CORPUS_MAX_DURATION_S,
            },
            "trials": trials,
        }
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "persona"
