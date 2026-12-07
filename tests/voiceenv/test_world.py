"""World state hashing, diff and grading.

The fixture is an excerpt of an EVA scenario DB (MIT, see its ``_license`` key).
"""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from superdialog.voiceenv.spec import WorldSpec
from superdialog.voiceenv.world import (
    World,
    check_task,
    compute_db_diff,
    get_dict_hash,
    normalize_for_comparison,
)

FIXTURE = Path(__file__).parent / "fixtures" / "eva_airline_7.4.1.json"
PNR = "383S8U"


@pytest.fixture
def db() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text())


def _reservation(db: dict[str, Any]) -> dict[str, Any]:
    return db["reservations"][PNR]


# --- normalisation ---------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(1.0, 1), (-3.0, -3), (0.0, 0), (1.5, 1.5), (True, True), (7, 7)],
)
def test_normalize_numbers(raw: object, expected: object) -> None:
    out = normalize_for_comparison(raw)
    assert out == expected
    assert type(out) is type(expected)


def test_normalize_keeps_non_finite_floats() -> None:
    assert normalize_for_comparison(float("inf")) == float("inf")


@pytest.mark.parametrize("raw", ["none", "None", "NULL", " null ", "  Null  "])
def test_normalize_none_strings(raw: str) -> None:
    assert normalize_for_comparison(raw) is None


@pytest.mark.parametrize("raw", ["", "nonevent", "nullable", "hello"])
def test_normalize_keeps_other_strings(raw: str) -> None:
    assert normalize_for_comparison(raw) == raw


def test_normalize_recurses_and_sorts_order_independent_lists() -> None:
    raw = {"bookings": [{"id": 2}, {"id": 1.0}], "seats": ["b", "a"]}
    assert normalize_for_comparison(raw) == {
        "bookings": [{"id": 1}, {"id": 2}],
        "seats": ["b", "a"],
    }


def test_normalize_does_not_mutate_input(db: dict[str, Any]) -> None:
    before = copy.deepcopy(db)
    normalize_for_comparison(db)
    assert db == before


# --- hashing ---------------------------------------------------------------


def test_hash_is_sha256_hex(db: dict[str, Any]) -> None:
    digest = get_dict_hash(db)
    assert len(digest) == 64
    assert digest == get_dict_hash(json.loads(FIXTURE.read_text()))


def test_hash_ignores_key_order(db: dict[str, Any]) -> None:
    reordered = {k: db[k] for k in reversed(list(db))}
    assert get_dict_hash(reordered) == get_dict_hash(db)


def test_hash_ignores_normalisable_variants(db: dict[str, Any]) -> None:
    variant = copy.deepcopy(db)
    res = _reservation(variant)
    res["bookings"][0]["fare_paid"] = 312  # 312.0 in the fixture
    res["passengers"][0]["elite_status"] = "null"  # None in the fixture
    assert get_dict_hash(variant) == get_dict_hash(db)


def test_hash_changes_on_real_change(db: dict[str, Any]) -> None:
    changed = copy.deepcopy(db)
    _reservation(changed)["status"] = "changed"
    assert get_dict_hash(changed) != get_dict_hash(db)


def test_hash_of_empty_db() -> None:
    assert get_dict_hash({}) == get_dict_hash({})
    assert get_dict_hash({}) != get_dict_hash({"refunds": {}})


# --- diff ------------------------------------------------------------------

EMPTY_DIFF = {"tables_added": [], "tables_removed": [], "tables_modified": {}}


def test_identical_dbs_have_empty_diff(db: dict[str, Any]) -> None:
    assert compute_db_diff(db, copy.deepcopy(db)) == EMPTY_DIFF


def test_diff_field_value_mismatch(db: dict[str, Any]) -> None:
    actual = copy.deepcopy(db)
    _reservation(actual)["status"] = "changed"
    diff = compute_db_diff(db, actual)
    record = diff["tables_modified"]["reservations"]["records_modified"][PNR]
    assert record["fields_modified"]["status"] == {
        "type": "value_mismatch",
        "expected": "confirmed",
        "actual": "changed",
    }


def test_diff_tables_added_and_removed(db: dict[str, Any]) -> None:
    actual = copy.deepcopy(db)
    del actual["refunds"]
    actual["vouchers"] = {}
    diff = compute_db_diff(db, actual)
    assert diff["tables_added"] == ["vouchers"]
    assert diff["tables_removed"] == ["refunds"]
    assert diff["tables_modified"] == {}


def test_diff_records_added_and_removed(db: dict[str, Any]) -> None:
    actual = copy.deepcopy(db)
    actual["refunds"]["R1"] = {"amount": 10}
    actual["reservations"]["NEW1"] = actual["reservations"].pop(PNR)
    diff = compute_db_diff(db, actual)["tables_modified"]
    assert diff["refunds"]["records_added"] == ["R1"]
    assert diff["reservations"]["records_added"] == ["NEW1"]
    assert diff["reservations"]["records_removed"] == [PNR]


def test_diff_non_dict_table(db: dict[str, Any]) -> None:
    actual = copy.deepcopy(db)
    actual["_current_date"] = "2026-04-29"
    assert compute_db_diff(db, actual)["tables_modified"]["_current_date"] == {
        "type": "non_dict_table",
        "expected": "2026-04-28",
        "actual": "2026-04-29",
    }


def test_diff_list_length_and_type_mismatch(db: dict[str, Any]) -> None:
    actual = copy.deepcopy(db)
    res = _reservation(actual)
    res["bookings"].append({"journey_id": "X"})
    res["fare_type"] = 1
    fields = compute_db_diff(db, actual)["tables_modified"]["reservations"][
        "records_modified"
    ][PNR]["fields_modified"]
    assert fields["bookings"]["type"] == "list_length_mismatch"
    assert fields["bookings"]["expected_length"] == 1
    assert fields["fare_type"]["type"] == "type_mismatch"


def test_diff_nested_list_element(db: dict[str, Any]) -> None:
    actual = copy.deepcopy(db)
    _reservation(actual)["passengers"][0]["seat_preference"] = "window"
    fields = compute_db_diff(db, actual)["tables_modified"]["reservations"][
        "records_modified"
    ][PNR]["fields_modified"]
    assert fields["passengers"]["type"] == "list_differences"
    assert fields["passengers"]["differences"][0]["index"] == 0


def test_diff_fields_added_and_removed(db: dict[str, Any]) -> None:
    actual = copy.deepcopy(db)
    res = _reservation(actual)
    del res["fare_type"]
    res["note"] = "vip"
    record = compute_db_diff(db, actual)["tables_modified"]["reservations"][
        "records_modified"
    ][PNR]
    assert record["fields_added"] == ["note"]
    assert record["fields_removed"] == ["fare_type"]


def test_diff_ignores_reordered_order_independent_list() -> None:
    expected = {"t": {"r": {"bookings": [{"id": 1}, {"id": 2}]}}}
    actual = {"t": {"r": {"bookings": [{"id": 2}, {"id": 1.0}]}}}
    assert compute_db_diff(expected, actual) == EMPTY_DIFF


def test_diff_reports_reordered_ordinary_list() -> None:
    expected = {"t": {"r": {"seats": ["a", "b"]}}}
    actual = {"t": {"r": {"seats": ["b", "a"]}}}
    assert compute_db_diff(expected, actual)["tables_modified"]["t"]


# --- grade A world -----------------------------------------------------------


def _cancel(params: dict[str, Any], db: dict[str, Any], call_index: int) -> dict:
    db["reservations"][params["pnr"]]["status"] = "cancelled"
    return {"ok": True, "call_index": call_index}


def _lookup(params: dict[str, Any], db: dict[str, Any], call_index: int) -> dict:
    return db["reservations"][params["pnr"]]


def _world() -> World:
    handlers = {("post", "/cancel"): _cancel, ("GET", "/reservation"): _lookup}
    return World.from_fixture(FIXTURE, handlers)


async def _call(world: World, method: str, url: str, body: Any = None) -> Any:
    return await world.http(method=method, url=url, headers={}, body=body, timeout=5.0)


async def test_post_routes_to_handler_and_records_state_change() -> None:
    world = _world()
    before = get_dict_hash(world.db)
    status, result = await _call(
        world, "POST", "https://api.example.com/cancel", {"pnr": PNR}
    )
    assert (status, result) == (200, {"ok": True, "call_index": 0})
    assert _reservation(world.db)["status"] == "cancelled"
    [call] = world.calls
    assert call.call_index == 0
    assert (call.method, call.path, call.params) == ("POST", "/cancel", {"pnr": PNR})
    assert call.status == 200
    assert call.state_before_hash == before
    assert call.state_after_hash == get_dict_hash(world.db) != before


async def test_get_uses_query_params_and_ignores_host() -> None:
    world = _world()
    status, result = await _call(world, "get", f"http://x/reservation?pnr={PNR}")
    assert status == 200
    assert result["confirmation_number"] == PNR
    [call] = world.calls
    assert call.params == {"pnr": PNR}
    assert call.state_before_hash == call.state_after_hash


async def test_call_index_increments_across_calls() -> None:
    world = _world()
    await _call(world, "GET", f"/reservation?pnr={PNR}")
    status, result = await _call(world, "POST", "/cancel", {"pnr": PNR})
    assert result["call_index"] == 1
    assert [c.call_index for c in world.calls] == [0, 1]


async def test_unknown_route_is_404_and_recorded() -> None:
    world = _world()
    status, result = await _call(world, "DELETE", "/cancel", {"pnr": PNR})
    assert status == 404
    assert "DELETE /cancel" in result["error"]
    assert world.calls[0].status == 404


async def test_handler_error_is_500_and_recorded() -> None:
    world = _world()
    status, result = await _call(world, "POST", "/cancel", {"pnr": "NOPE"})
    assert status == 500
    assert "KeyError" in result["error"]
    call = world.calls[0]
    assert call.status == 500
    assert call.state_before_hash == call.state_after_hash


async def test_missing_body_passes_empty_params() -> None:
    seen: list[dict[str, Any]] = []

    def _echo(params: dict[str, Any], db: dict[str, Any], i: int) -> dict:
        seen.append(params)
        return {}

    world = World({}, {("POST", "/echo"): _echo})
    assert await _call(world, "POST", "http://h/echo") == (200, {})
    assert seen == [{}]


def test_check_matches_expected_state(db: dict[str, Any]) -> None:
    world = World(copy.deepcopy(db), {})
    _reservation(db)["bookings"][0]["fare_paid"] = 312  # normalises equal
    result = world.check(db)
    assert (result.state, result.task_completion, result.diff) == (
        "verified",
        1,
        None,
    )


async def test_check_mismatch_returns_diff(db: dict[str, Any]) -> None:
    world = _world()
    await _call(world, "POST", "/cancel", {"pnr": PNR})
    result = world.check(db)
    assert result.task_completion == 0
    assert result.diff is not None
    record = result.diff["tables_modified"]["reservations"]["records_modified"]
    assert record[PNR]["fields_modified"]["status"]["actual"] == "cancelled"


# --- grading by verification grade ----------------------------------------


class _Backend:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state

    async def fetch_state(self) -> dict[str, Any]:
        return self.state


class _DownBackend:
    async def fetch_state(self) -> dict[str, Any]:
        raise ConnectionError("backend down")


def _grade(tools: str, expected: dict[str, Any] | None = None) -> WorldSpec:
    fixture = FIXTURE if tools == "sandbox" else None
    return WorldSpec.model_validate(
        {"tools": tools, "fixture": fixture, "expected_final_state": expected}
    )


async def test_grade_c_is_unavailable() -> None:
    result = await check_task(_grade("none"))
    assert (result.state, result.task_completion, result.diff) == (
        "unavailable",
        None,
        None,
    )


async def test_grade_a_checks_the_world(db: dict[str, Any]) -> None:
    world = World(copy.deepcopy(db), {})
    assert (await check_task(_grade("sandbox", db), world=world)).task_completion
    _reservation(world.db)["status"] = "changed"
    result = await check_task(_grade("sandbox", db), world=world)
    assert result.task_completion == 0
    assert result.diff is not None


async def test_grade_b_checks_the_backend_state(db: dict[str, Any]) -> None:
    spec = _grade("sidecar", db)
    match = await check_task(spec, verifier=_Backend(copy.deepcopy(db)))
    assert (match.state, match.task_completion) == ("verified", 1)
    changed = copy.deepcopy(db)
    del changed["refunds"]
    miss = await check_task(spec, verifier=_Backend(changed))
    assert miss.task_completion == 0
    assert miss.diff is not None
    assert miss.diff["tables_removed"] == ["refunds"]


async def test_backend_failure_propagates(db: dict[str, Any]) -> None:
    with pytest.raises(ConnectionError):
        await check_task(_grade("sidecar", db), verifier=_DownBackend())


@pytest.mark.parametrize(
    ("tools", "needs"), [("sandbox", "World"), ("sidecar", "SidecarVerifier")]
)
async def test_missing_grade_collaborator_raises(
    db: dict[str, Any], tools: str, needs: str
) -> None:
    with pytest.raises(ValueError, match=needs):
        await check_task(_grade(tools, db))
