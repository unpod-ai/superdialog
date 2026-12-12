"""The superdialog adapter: playbook events -> EpisodeEvents, world wiring."""

from pathlib import Path

import pytest

from superdialog import DialogMachine
from superdialog.playbook.events import (
    AdvanceEvent,
    DegradedEvent,
    SessionEndEvent,
    SlotWriteEvent,
    SteeringNoteEvent,
    ToolCallEvent,
    ToolResultEvent,
    UtteranceEvent,
)
from superdialog.voiceenv.adapters.superdialog import (
    PlaybookEndpoint,
    check_ref,
    playbook_endpoint,
    translate,
    yaml_fingerprint,
)
from superdialog.voiceenv.world import World
from tests.playbook.test_models import MINIMAL_YAML


def _playbook(tmp_path: Path) -> Path:
    path = tmp_path / "play.yaml"
    path.write_text(MINIMAL_YAML)
    return path


def test_translate_tool_and_state_events() -> None:
    assert translate(ToolCallEvent(tool="book", args={"day": "fri"})) == (
        "agent",
        "tool_call",
        {"tool": "book", "args": {"day": "fri"}},
    )
    actor, kind, payload = translate(
        ToolResultEvent(tool="book", ok=False, status=500, error="boom")
    )  # type: ignore[misc]
    assert (actor, kind) == ("tool", "tool_result")
    assert payload == {
        "tool": "book",
        "ok": False,
        "status": 500,
        "data": None,
        "error": "boom",
    }
    assert translate(
        AdvanceEvent(from_checkpoint="a", to_checkpoint="b", rule="r1")
    ) == ("agent", "advance", {"from": "a", "to": "b", "rule": "r1"})
    slot = translate(
        SlotWriteEvent(key="day", value="fri", status="confirmed", by="director")
    )
    assert slot == (
        "agent",
        "slot_write",
        {"key": "day", "value": "fri", "status": "confirmed", "entity": "caller"},
    )
    assert translate(DegradedEvent(detail="timeout"))[1] == "degraded"  # type: ignore[index]
    assert translate(SessionEndEvent(outcome="booked")) == (
        "agent",
        "session_end",
        {"outcome": "booked"},
    )


def test_utterances_and_notes_are_not_translated() -> None:
    assert translate(UtteranceEvent(role="user", text="hi")) is None
    assert translate(SteeringNoteEvent(text="steer")) is None


def test_drain_returns_only_new_events(tmp_path: Path) -> None:
    endpoint = PlaybookEndpoint(str(_playbook(tmp_path)), agent_model="openai/x")
    log = endpoint._machine.event_log
    log.append(UtteranceEvent(role="user", text="hi"))
    log.append(ToolCallEvent(tool="book"))
    assert [k for _, k, _ in endpoint.drain_events()] == ["tool_call"]
    assert endpoint.drain_events() == []
    log.append(ToolResultEvent(tool="book", ok=True))
    assert [k for _, k, _ in endpoint.drain_events()] == ["tool_result"]


def test_reset_forgets_drain_position(tmp_path: Path) -> None:
    endpoint = PlaybookEndpoint(str(_playbook(tmp_path)), agent_model="openai/x")
    endpoint._machine.event_log.append(ToolCallEvent(tool="book"))
    endpoint.drain_events()
    endpoint.reset()
    endpoint._machine.event_log.append(ToolCallEvent(tool="again"))
    assert [p["tool"] for _, _, p in endpoint.drain_events()] == ["again"]


def test_drain_without_event_log(tmp_path: Path) -> None:
    endpoint = PlaybookEndpoint(str(_playbook(tmp_path)), agent_model="openai/x")
    endpoint._machine = object()  # type: ignore[assignment]
    assert endpoint.drain_events() == []


def test_playbook_runtime_http_is_the_world(tmp_path: Path) -> None:
    world = World({"bookings": {}}, {})
    endpoint = playbook_endpoint(
        _playbook(tmp_path), agent_model="openai/x", world=world
    )
    executor_http = endpoint._machine._ensure_backend().runtime._executor._http
    assert executor_http == world.http


def test_no_world_keeps_production_http(tmp_path: Path) -> None:
    from superdialog.playbook import httpx_http

    endpoint = playbook_endpoint(_playbook(tmp_path), agent_model="openai/x")
    assert endpoint._machine._ensure_backend().runtime._executor._http is httpx_http


def test_graph_engine_has_no_event_log() -> None:
    from superdialog import Flow

    flow = Flow.model_validate(
        {
            "id": "t",
            "system_prompt": "s",
            "initial_node": "n",
            "nodes": [{"id": "n", "name": "N", "edges": [], "is_final": True}],
        }
    )
    assert DialogMachine(flow, llm="openai/x").event_log is None


def test_check_ref_matches_fingerprint(tmp_path: Path) -> None:
    path = _playbook(tmp_path)
    fp = yaml_fingerprint(MINIMAL_YAML)
    assert len(fp) == 16
    check_ref(f"clinic@{fp}", path)
    check_ref("clinic", path)
    check_ref("clinic@*", path)


def test_check_ref_rejects_stale_pin(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pinned to 0000"):
        check_ref("clinic@0000000000000000", _playbook(tmp_path))
