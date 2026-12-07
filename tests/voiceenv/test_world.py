"""World state hashing, diff and grading.

The fixture is an excerpt of an EVA scenario DB (MIT, see its ``_license`` key).
"""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from superdialog.voiceenv.world import (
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
