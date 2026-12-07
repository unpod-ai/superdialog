"""The single per-episode event log, shared by every actor and written as JSONL.

Self-contained on purpose: the superdialog adapter translates playbook events
into EpisodeEvents, so this module never imports the playbook runtime.
"""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

Actor = Literal["user", "agent", "tool", "transport", "judge"]


class EpisodeEvent(BaseModel):
    """One event; ``seq`` is assigned by :class:`EpisodeLog` on ingestion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    episode_id: str
    seq: PositiveInt
    actor: Actor
    kind: str
    monotonic_ms: float
    media_time_ms: float | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class EpisodeLog:
    """Append-only log of one episode; each event hits the file as it arrives.

    ``clock`` returns seconds, like :func:`time.monotonic`. The file must not
    exist yet, so two episodes never share one log.
    """

    # ponytail: not thread-safe; add a lock if a transport emits from threads.

    def __init__(
        self,
        episode_id: str,
        path: str | Path,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.episode_id = episode_id
        self.path = Path(path)
        self.path.touch(exist_ok=False)
        self.events: list[EpisodeEvent] = []
        self._clock = clock

    def emit(
        self,
        actor: Actor,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        media_time_ms: float | None = None,
    ) -> EpisodeEvent:
        """Stamp the next ``seq`` and the clock, write the event, return it."""
        event = EpisodeEvent(
            episode_id=self.episode_id,
            seq=len(self.events) + 1,
            actor=actor,
            kind=kind,
            monotonic_ms=self._clock() * 1000,
            media_time_ms=media_time_ms,
            payload=payload or {},
        )
        with self.path.open("a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")
        self.events.append(event)
        return event


def read_log(path: str | Path) -> list[EpisodeEvent]:
    """Read an episode log back from JSONL, in file order."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [EpisodeEvent.model_validate_json(line) for line in lines if line]
