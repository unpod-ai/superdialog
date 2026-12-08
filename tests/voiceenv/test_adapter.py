"""The superdialog adapter: playbook events -> EpisodeEvents, world wiring."""

from pathlib import Path

import pytest

from superdialog import DialogMachine
from superdialog.playbook.eval.models import CorpusSpec, EdgeScenario, PersonaSpec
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
    playbook_tools,
    specs_from_corpus,
    translate,
    yaml_fingerprint,
)
from superdialog.voiceenv.spec import spec_hash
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


# --- Declared tools and corpus conversion ----------------------------------

CLOCK = "2026-12-07T10:30:00+05:30"


def test_playbook_tools_marks_writes(tmp_path: Path) -> None:
    tools = playbook_tools(_playbook(tmp_path))
    assert tools == [
        {
            "name": "hold_slot",
            "type": "http",
            "method": "POST",
            "url": "{{ env.API_BASE_URL }}/slots/hold",
            "arguments": [],
            "tool_type": "write",
        }
    ]


def test_safe_method_tool_is_a_read(tmp_path: Path) -> None:
    path = tmp_path / "play.yaml"
    path.write_text(MINIMAL_YAML.replace("method: POST", "method: get"))
    assert playbook_tools(path)[0]["tool_type"] == "read"


def _corpus(*personas: PersonaSpec) -> CorpusSpec:
    return CorpusSpec(
        persona_tests=list(personas),
        edge_scenarios=[
            EdgeScenario(checkpoint_id="b.c", utterance="x", expected_advance=None)
        ],
    )


def test_corpus_personas_become_valid_specs() -> None:
    persona = PersonaSpec(
        name="Busy Mom!",
        traits="rushed, terse",
        goal="Book a cleaning on Friday",
        max_turns=9,
        opening="Hi, quick one",
        ground_truth_slots={"name": "Asha"},
        topics=["Friday slot"],
    )
    [spec] = specs_from_corpus(
        _corpus(persona), playbook_ref="Clinic Desk@abc", clock=CLOCK, trials=5
    )
    assert spec.id == "clinic_desk.busy_mom"
    assert spec.agent.ref == "Clinic Desk@abc"  # type: ignore[union-attr]
    assert spec.user.goal == "Book a cleaning on Friday"
    assert spec.user.decision_tree.must_have_criteria == ("Friday slot",)
    assert "Book a cleaning on Friday" in spec.user.decision_tree.resolution_condition
    assert spec.user.facts == {"name": "Asha"}
    assert spec.user.persona.behavior == "rushed, terse"
    assert spec.user.opening == "Hi, quick one"
    assert spec.world.tools == "none"
    assert (spec.budgets.max_turns, spec.trials) == (9, 5)


def test_corpus_conversion_is_deterministic() -> None:
    persona = PersonaSpec(name="a", traits="t", goal="g")
    first = specs_from_corpus(_corpus(persona), playbook_ref="pb", clock=CLOCK)
    again = specs_from_corpus(_corpus(persona), playbook_ref="pb", clock=CLOCK)
    assert spec_hash(first[0]) == spec_hash(again[0])
    other = specs_from_corpus(
        _corpus(PersonaSpec(name="b", traits="t", goal="g")),
        playbook_ref="pb",
        clock=CLOCK,
    )
    assert first[0].seed != other[0].seed


def test_empty_corpus_and_bad_clock() -> None:
    assert specs_from_corpus(CorpusSpec(), playbook_ref="pb", clock=CLOCK) == []
    from pydantic import ValidationError

    with pytest.raises(ValidationError):  # clock must carry an offset
        specs_from_corpus(
            _corpus(PersonaSpec(name="a", traits="t", goal="g")),
            playbook_ref="pb",
            clock="2026-12-07T10:30:00",
        )
