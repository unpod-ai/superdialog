"""EpisodeSpec loading, validation and hashing."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from superdialog.voiceenv.spec import EpisodeSpec, load_spec, spec_hash

VALID = """\
schema: voiceenv/v1
id: acme.booking.reschedule
seed: 4829001
clock: "2026-12-07T10:30:00+05:30"
agent: {kind: playbook, ref: pb_123@abc}
user:
  goal: Move my appointment to Friday
  decision_tree:
    must_have_criteria: [new slot is on Friday]
    resolution_condition: agent confirms the Friday slot
    failure_condition: no Friday slot after two searches
  facts: {name: Asha, phone: "+911234567890"}
  persona: {behavior: impatient, language: hi-en}
  opening: Hi, I need to move my appointment
world:
  fixture: fixtures/acme/clinic.json
  tools: sandbox
  expected_final_state: {appointments: {a1: {day: friday}}}
transport: text
perturbation: {snr_db: 15}
oracle: {forbidden: [claims_booking_without_receipt]}
budgets: {max_turns: 14, max_duration_s: 240}
"""


def _write(tmp_path: Path, data: dict | str) -> Path:
    path = tmp_path / "spec.yaml"
    text = data if isinstance(data, str) else yaml.safe_dump(data)
    path.write_text(text)
    return path


def _data() -> dict:
    return yaml.safe_load(VALID)


def _error_locs(exc: ValidationError) -> set[str]:
    return {".".join(str(p) for p in err["loc"]) for err in exc.errors()}


def test_valid_spec_loads_with_defaults(tmp_path: Path) -> None:
    spec = load_spec(_write(tmp_path, VALID))
    assert spec.id == "acme.booking.reschedule"
    assert spec.clock.utcoffset() is not None
    assert spec.agent.kind == "playbook"
    assert spec.user.decision_tree.must_have_criteria == ("new slot is on Friday",)
    assert spec.user.decision_tree.edge_cases == ()
    assert spec.user.persona.interrupt_after_ms is None
    assert spec.world.tools == "sandbox"
    assert spec.oracle.required == ()
    assert spec.trials == 3


def test_spec_is_immutable(tmp_path: Path) -> None:
    spec = load_spec(_write(tmp_path, VALID))
    with pytest.raises(ValidationError):
        spec.trials = 5  # type: ignore[misc]
    with pytest.raises(ValidationError):
        spec.user.goal = "other"  # type: ignore[misc]


def test_pipe_agent_and_unquoted_yaml_clock(tmp_path: Path) -> None:
    text = VALID.replace("{kind: playbook, ref: pb_123@abc}", "{kind: pipe, id: p1}")
    text = text.replace('"2026-12-07T10:30:00+05:30"', "2026-12-07T10:30:00+05:30")
    spec = load_spec(_write(tmp_path, text))
    assert spec.agent.kind == "pipe"
    assert spec.agent.id == "p1"
    assert spec.clock.utcoffset() is not None


def test_grade_c_needs_no_fixture_or_expected_state(tmp_path: Path) -> None:
    data = _data()
    data["world"] = {"tools": "none"}
    assert load_spec(_write(tmp_path, data)).world.fixture is None


def test_same_file_same_hash(tmp_path: Path) -> None:
    path = _write(tmp_path, VALID)
    assert spec_hash(load_spec(path)) == spec_hash(load_spec(path))
    assert len(spec_hash(load_spec(path))) == 64


def test_hash_ignores_key_order(tmp_path: Path) -> None:
    data = _data()
    reordered = {k: data[k] for k in reversed(list(data))}
    reordered["user"] = {k: data["user"][k] for k in reversed(list(data["user"]))}
    a = load_spec(_write(tmp_path, data))
    b = load_spec(_write(tmp_path, yaml.safe_dump(reordered, sort_keys=False)))
    assert spec_hash(a) == spec_hash(b)


def test_hash_changes_with_content(tmp_path: Path) -> None:
    data = _data()
    a = spec_hash(load_spec(_write(tmp_path, data)))
    data["seed"] = 1
    assert spec_hash(load_spec(_write(tmp_path, data))) != a


def test_default_trials_hash_like_explicit(tmp_path: Path) -> None:
    data = _data()
    a = spec_hash(load_spec(_write(tmp_path, data)))
    data["trials"] = 3
    assert spec_hash(load_spec(_write(tmp_path, data))) == a


def test_missing_user_goal_names_field(tmp_path: Path) -> None:
    data = _data()
    del data["user"]["goal"]
    with pytest.raises(ValidationError) as exc:
        load_spec(_write(tmp_path, data))
    assert "user.goal" in _error_locs(exc.value)
    assert "user.goal" in str(exc.value)


def test_unknown_world_grade_names_field(tmp_path: Path) -> None:
    data = _data()
    data["world"]["tools"] = "mock"
    with pytest.raises(ValidationError) as exc:
        load_spec(_write(tmp_path, data))
    assert "world.tools" in _error_locs(exc.value)


@pytest.mark.parametrize(
    ("path", "value", "loc"),
    [
        (("schema",), "voiceenv/v2", "schema"),
        (("clock",), "2026-12-07T10:30:00", "clock"),
        (("transport",), "pstn", "transport"),
        (("trials",), 0, "trials"),
        (("budgets", "max_turns"), 0, "budgets.max_turns"),
        (
            ("user", "persona", "interrupt_after_ms"),
            -1,
            "user.persona.interrupt_after_ms",
        ),
        (
            ("user", "decision_tree", "failure_condition"),
            None,
            "user.decision_tree.failure_condition",
        ),
        (("agent", "kind"), "robot", "agent"),
        (("budgets", "max_turn"), 3, "budgets.max_turn"),
    ],
)
def test_invalid_fields_name_the_field(
    tmp_path: Path, path: tuple[str, ...], value: object, loc: str
) -> None:
    data = _data()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValidationError) as exc:
        load_spec(_write(tmp_path, data))
    assert loc in str(exc.value)


@pytest.mark.parametrize(
    ("world", "field"),
    [
        ({"tools": "sandbox", "expected_final_state": {}}, "world.fixture"),
        ({"tools": "sandbox", "fixture": "f.json"}, "world.expected_final_state"),
        ({"tools": "sidecar"}, "world.expected_final_state"),
    ],
)
def test_graded_world_requires_what_it_checks(
    tmp_path: Path, world: dict, field: str
) -> None:
    data = _data()
    data["world"] = world
    with pytest.raises(ValidationError) as exc:
        load_spec(_write(tmp_path, data))
    assert field in str(exc.value)


def test_empty_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_spec(_write(tmp_path, ""))


def test_model_validate_matches_load(tmp_path: Path) -> None:
    spec = EpisodeSpec.model_validate(_data())
    assert spec == load_spec(_write(tmp_path, VALID))
