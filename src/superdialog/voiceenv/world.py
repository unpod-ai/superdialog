"""The episode world: state hashing and the table/record/field diff."""

import hashlib
import json
import math
from typing import Any

# Ported from ServiceNow EVA (MIT) src/eva/utils/hash_utils.py@d52de21
# Changes: hash_file/hash_directory dropped; get_dict_hash no longer skips a
# "session" key (EVA checks auth separately, we have no such check).

# ponytail: EVA's airline/ITSM field names; make this per-fixture when a
# VoiceEnv domain needs its own order-independent lists.
ORDER_INDEPENDENT_LIST_FIELDS: frozenset[str] = frozenset(
    {
        "standby_list",
        "notifications",
        "bookings",
        "system_accounts",
        "group_memberships",
        "asset_recoveries",
    }
)


def _sort_key(item: Any) -> str:
    return json.dumps(item, sort_keys=True, default=str)


def normalize_for_comparison(obj: Any) -> Any:
    """Return a normalised copy of a JSON value for hashing and diffing.

    Whole finite floats become ints, ``"none"``/``"null"`` strings become
    ``None``, and lists under ``ORDER_INDEPENDENT_LIST_FIELDS`` are sorted.
    """
    if isinstance(obj, dict):
        normalized = {}
        for key, value in obj.items():
            norm = normalize_for_comparison(value)
            if key in ORDER_INDEPENDENT_LIST_FIELDS and isinstance(norm, list):
                norm = sorted(norm, key=_sort_key)
            normalized[key] = norm
        return normalized
    if isinstance(obj, list):
        return [normalize_for_comparison(item) for item in obj]
    if isinstance(obj, float):
        return int(obj) if math.isfinite(obj) and obj.is_integer() else obj
    if isinstance(obj, str) and obj.strip().lower() in ("none", "null"):
        return None
    return obj


def get_dict_hash(obj: dict[str, Any]) -> str:
    """SHA-256 of the normalised state as canonical JSON (tau-2 bench style)."""
    serialized = json.dumps(
        normalize_for_comparison(obj),
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode()).hexdigest()


def compute_db_diff(
    expected_db: dict[str, Any], actual_db: dict[str, Any]
) -> dict[str, Any]:
    """Diff two DB states by table, then record, then field.

    Returns ``tables_added``, ``tables_removed`` and ``tables_modified``; each
    modified table lists ``records_added``, ``records_removed`` and
    ``records_modified`` with field-level changes.
    """
    expected_tables, actual_tables = set(expected_db), set(actual_db)
    diff: dict[str, Any] = {
        "tables_added": sorted(actual_tables - expected_tables),
        "tables_removed": sorted(expected_tables - actual_tables),
        "tables_modified": {},
    }
    for table in sorted(expected_tables & actual_tables):
        expected, actual = expected_db[table], actual_db[table]
        # Non-dict tables (e.g. EVA's ``_current_date``) compare whole.
        if not isinstance(expected, dict) or not isinstance(actual, dict):
            if expected != actual:
                diff["tables_modified"][table] = {
                    "type": "non_dict_table",
                    "expected": expected,
                    "actual": actual,
                }
            continue
        table_diff = _compute_table_diff(expected, actual)
        if table_diff:
            diff["tables_modified"][table] = table_diff
    return diff


def _compute_table_diff(
    expected_table: dict[str, Any], actual_table: dict[str, Any]
) -> dict[str, Any] | None:
    expected_keys, actual_keys = set(expected_table), set(actual_table)
    modified = {}
    for key in sorted(expected_keys & actual_keys):
        record_diff = _compute_record_diff(expected_table[key], actual_table[key])
        if record_diff:
            modified[str(key)] = record_diff
    table_diff = {
        "records_added": sorted(actual_keys - expected_keys),
        "records_removed": sorted(expected_keys - actual_keys),
        "records_modified": modified,
    }
    return table_diff if any(table_diff.values()) else None


def _compute_record_diff(
    expected: Any, actual: Any, field_name: str = ""
) -> dict[str, Any] | None:
    expected = normalize_for_comparison(expected)
    actual = normalize_for_comparison(actual)
    if expected == actual:
        return None
    if type(expected) is not type(actual):
        return {
            "type": "type_mismatch",
            "expected": expected,
            "actual": actual,
            "expected_type": type(expected).__name__,
            "actual_type": type(actual).__name__,
        }
    if isinstance(expected, dict):
        return _compute_dict_diff(expected, actual)
    if isinstance(expected, list):
        return _compute_list_diff(expected, actual, field_name)
    return {"type": "value_mismatch", "expected": expected, "actual": actual}


def _compute_dict_diff(
    expected: dict[str, Any], actual: dict[str, Any]
) -> dict[str, Any] | None:
    expected_keys, actual_keys = set(expected), set(actual)
    modified = {}
    for key in sorted(expected_keys & actual_keys):
        nested = _compute_record_diff(expected[key], actual[key], field_name=key)
        if nested:
            modified[key] = nested
    field_diff = {
        "fields_added": sorted(actual_keys - expected_keys),
        "fields_removed": sorted(expected_keys - actual_keys),
        "fields_modified": modified,
    }
    return field_diff if any(field_diff.values()) else None


def _compute_list_diff(
    expected: list[Any], actual: list[Any], field_name: str
) -> dict[str, Any] | None:
    if field_name in ORDER_INDEPENDENT_LIST_FIELDS:
        expected = sorted(expected, key=_sort_key)
        actual = sorted(actual, key=_sort_key)
    if len(expected) != len(actual):
        return {
            "type": "list_length_mismatch",
            "expected": expected,
            "actual": actual,
            "expected_length": len(expected),
            "actual_length": len(actual),
        }
    differences = [
        {"index": i, "diff": item_diff}
        for i, (exp, act) in enumerate(zip(expected, actual))
        if (item_diff := _compute_record_diff(exp, act))
    ]
    return (
        {"type": "list_differences", "differences": differences}
        if differences
        else None
    )


# End of the EVA port.
