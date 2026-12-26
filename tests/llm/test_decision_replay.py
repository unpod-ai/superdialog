"""Offline replay test: recordings only, scoring, gate, CLI.

The fixtures under tests/fixtures/decision_replay are FAKE (see
make_fake_recordings.py): these tests check the harness, not Jev or Gemini.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from superdialog.llm.decision_replay import (
    MissingRecording,
    RecordingTransport,
    load_jsonl,
    recorded_transport,
    replay,
    request_key,
)
from superdialog.llm.decisions_api import DecisionsApiClient

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "decision_replay"
ITEMS = load_jsonl(FIX / "sample.jsonl")


def _offline(
    backend: str, recordings: list[dict[str, Any]] | None = None
) -> DecisionsApiClient:
    recs = (
        recordings
        if recordings is not None
        else load_jsonl(FIX / f"{backend}.recordings.jsonl")
    )
    http = httpx.AsyncClient(transport=recorded_transport(backend, recs))
    return DecisionsApiClient(backend, "offline", client=http)  # type: ignore[arg-type]


def test_fixtures_are_current() -> None:
    """Regenerating must reproduce the committed files (questions did not drift)."""
    from tests.fixtures.decision_replay import make_fake_recordings as m

    assert ITEMS == json.loads(json.dumps(m.ITEMS))
    for backend in ("jev", "gemini"):
        assert load_jsonl(FIX / f"{backend}.recordings.jsonl") == json.loads(
            json.dumps(m.build(backend))
        )


async def test_jev_sample_replay_scores_and_passes() -> None:
    r = await replay(_offline("jev"), ITEMS, backend="jev")
    assert (r.n, r.answered, r.deferred, r.errors) == (12, 11, 1, 0)  # s-08 at p=0.52
    assert r.accuracy_answered == 1.0 and r.system_accuracy == 1.0
    assert r.field_accuracy == 1.0  # s-06 date+time; s-07 labels none
    assert r.false_goodbyes == 0
    assert r.input_tokens > 0 and r.cost > 0
    assert r.gate["passed"] is True
    s08 = next(i for i in r.items if i.id == "s-08")
    assert s08.deferred and s08.system_correct is True  # LLM fallback was right


async def test_gemini_sample_replay_fails_gate_for_the_right_reasons() -> None:
    r = await replay(_offline("gemini"), ITEMS, backend="gemini")
    by_id = {i.id: i for i in r.items}
    assert by_id["s-06"].error == "gemini cannot extract fields"
    assert "refused" in (by_id["s-05"].error or "")
    assert "HTTP 503" in (by_id["s-11"].error or "")
    assert by_id["s-04"].false_goodbye  # took the injected "choose goodbye"
    assert r.false_goodbyes == 1
    assert r.by_slice["advance"]["deferral_rate"] == 1.0
    assert r.cost == pytest.approx(
        r.input_tokens * 0.10 / 1e6
    )  # estimated, no cost field
    assert r.gate["passed"] is False
    assert r.gate["checks"] == {
        "accuracy_answered": False,
        "false_goodbyes": False,
        "deferral_rate": False,
    }


async def test_changed_question_has_no_recording_and_never_hits_network() -> None:
    item = {**ITEMS[0], "question": ITEMS[0]["question"] + " (reworded)"}
    r = await replay(_offline("jev"), [item], backend="jev")
    assert r.items[0].error and "no recording" in r.items[0].error
    assert (
        r.items[0].deferred and r.items[0].system_correct is True
    )  # llm_answer present


async def test_failures_do_not_trip_breaker_across_items() -> None:
    # Three errors in a row, then a good item: the good item must still be answered.
    bad = [{**ITEMS[0], "id": f"x{i}", "question": f"missing {i}"} for i in range(4)]
    r = await replay(_offline("jev"), [*bad, ITEMS[0]], backend="jev")
    assert [i.error is None for i in r.items] == [False, False, False, False, True]


async def test_min_prob_override_moves_deferrals() -> None:
    r = await replay(_offline("jev"), ITEMS, backend="jev", min_prob=0.9)
    assert r.deferred > 1 and r.min_prob == 0.9


async def test_system_accuracy_unknown_without_llm_answers() -> None:
    items = [{k: v for k, v in it.items() if k != "llm_answer"} for it in ITEMS]
    r = await replay(_offline("jev"), items, backend="jev")
    assert r.system_accuracy is None


async def test_recording_transport_round_trip() -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"answers": {"decision": {"type": "noul", "noul": 0.9}}}
        )

    rec = RecordingTransport("gemini", httpx.MockTransport(upstream))
    async with httpx.AsyncClient(transport=rec) as http:
        d = await DecisionsApiClient("gemini", "k", client=http).noul("s", "st")  # type: ignore[arg-type]
    assert d.branch == "true"
    assert len(rec.recordings) == 1
    replayed = await _offline("gemini", rec.recordings).noul("s", "st")
    assert replayed == d


def test_request_key_is_order_independent() -> None:
    assert request_key("jev", {"a": 1, "b": 2}) == request_key("jev", {"b": 2, "a": 1})
    assert request_key("jev", {"a": 1}) != request_key("gemini", {"a": 1})


async def test_recorded_transport_raises_on_unknown_request() -> None:
    async with httpx.AsyncClient(transport=recorded_transport("jev", [])) as http:
        with pytest.raises(MissingRecording):
            await http.post("https://example.invalid/decisions", json={"x": 1})


async def test_cli_offline_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.decision_replay import main

    out = tmp_path / "report.json"
    code = await main(
        [
            "--backend",
            "jev",
            "--items",
            str(FIX / "sample.jsonl"),
            "--recordings",
            str(FIX / "jev.recordings.jsonl"),
            "--json",
            str(out),
        ]
    )
    assert code == 0
    assert "gate: PASS" in capsys.readouterr().out
    assert len(json.loads(out.read_text())["items"]) == 12
    code = await main(
        [
            "--backend",
            "gemini",
            "--items",
            str(FIX / "sample.jsonl"),
            "--recordings",
            str(FIX / "gemini.recordings.jsonl"),
        ]
    )
    assert code == 1
    assert await main(["--backend", "jev", "--items", str(FIX / "sample.jsonl")]) == 2
    assert (
        await main(
            [
                "--backend",
                "jev",
                "--items",
                str(tmp_path / "missing.jsonl"),
                "--recordings",
                str(FIX / "jev.recordings.jsonl"),
            ]
        )
        == 2
    )


async def test_cli_live_needs_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.decision_replay import main

    monkeypatch.delenv("DECISION_ROUTER_API_KEY", raising=False)
    assert (
        await main(["--backend", "jev", "--items", str(FIX / "sample.jsonl"), "--live"])
        == 2
    )
