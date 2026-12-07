"""EpisodeLog: one ordered JSONL log per episode across all actors."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from superdialog.voiceenv.events import EpisodeLog, read_log


def _clock(*seconds: float) -> Callable[[], float]:
    ticks = iter(seconds)
    return lambda: next(ticks)


def _log(tmp_path: Path, *seconds: float) -> EpisodeLog:
    return EpisodeLog("ep1", tmp_path / "events.jsonl", clock=_clock(*seconds))


def test_ordered_log_across_actors(tmp_path: Path) -> None:
    log = _log(tmp_path, 1.0, 1.5, 1.5, 2.25)
    log.emit("user", "utterance", {"text": "hi"})
    log.emit("tool", "call", {"path": "/cancel"})
    log.emit("agent", "utterance", {"text": "done"})
    log.emit("judge", "verdict", {"task_completion": 1})
    assert [e.seq for e in log.events] == [1, 2, 3, 4]
    assert [e.actor for e in log.events] == ["user", "tool", "agent", "judge"]
    assert [e.monotonic_ms for e in log.events] == [1000.0, 1500.0, 1500.0, 2250.0]
    assert read_log(log.path) == log.events


def test_each_event_is_written_as_one_json_line(tmp_path: Path) -> None:
    log = _log(tmp_path, 0.0, 0.02)
    log.emit("transport", "media", media_time_ms=20.0)
    first = json.loads(log.path.read_text().splitlines()[0])
    assert first == {
        "episode_id": "ep1",
        "seq": 1,
        "actor": "transport",
        "kind": "media",
        "monotonic_ms": 0.0,
        "media_time_ms": 20.0,
        "payload": {},
    }
    log.emit("agent", "utterance")
    assert len(log.path.read_text().splitlines()) == 2


def test_media_time_defaults_to_none(tmp_path: Path) -> None:
    event = _log(tmp_path, 0.0).emit("user", "utterance")
    assert event.media_time_ms is None


def test_events_are_immutable(tmp_path: Path) -> None:
    event = _log(tmp_path, 0.0).emit("user", "utterance")
    with pytest.raises(ValidationError):
        event.seq = 9  # type: ignore[misc]


def test_rejected_event_takes_no_seq_and_is_not_written(tmp_path: Path) -> None:
    log = _log(tmp_path, 0.0, 1.0, 2.0)
    with pytest.raises(ValidationError):
        log.emit("caller", "utterance")  # type: ignore[arg-type]
    assert log.emit("user", "utterance").seq == 1
    assert len(read_log(log.path)) == 1


def test_existing_log_is_not_appended_to(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text("")
    with pytest.raises(FileExistsError):
        EpisodeLog("ep1", path)


def test_empty_log_reads_empty(tmp_path: Path) -> None:
    log = _log(tmp_path)
    assert read_log(log.path) == []


def test_default_clock_is_monotonic(tmp_path: Path) -> None:
    log = EpisodeLog("ep1", tmp_path / "events.jsonl")
    a = log.emit("user", "x").monotonic_ms
    b = log.emit("user", "y").monotonic_ms
    assert b >= a > 0
