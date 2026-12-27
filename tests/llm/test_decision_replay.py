"""Offline replay test: recordings only, scoring, gate, CLI.

The fixtures under tests/fixtures/decision_replay are FAKE (see
make_fake_recordings.py): these tests check the harness, not Jev or Gemini.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from superdialog.llm.decision import DecisionError
from superdialog.llm.decision_replay import (
    NO_PICK,
    MissingRecording,
    RecordingTransport,
    Report,
    check_items,
    load_jsonl,
    recorded_transport,
    replay,
    request_key,
)
from superdialog.llm.decisions_api import DecisionsApiClient
from superdialog.playbook import decider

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


GATE = {"min_exit_turns": 5}  # the sample has only five such turns


async def test_jev_sample_replay_scores_and_passes() -> None:
    r = await replay(_offline("jev"), ITEMS, backend="jev", gate=GATE)
    assert (r.n, r.turns, r.answered, r.deferred_turns, r.errors) == (14, 14, 13, 2, 0)
    assert r.accuracy_answered == 1.0 and r.system_accuracy == 1.0
    assert (r.false_exits, r.exit_turns_tested) == (0, 5)
    assert (r.missed_opt_outs, r.opt_outs_tested) == (0, 1)
    assert r.latency_p95_ms is None  # recordings have no timing
    assert r.cost == pytest.approx(r.input_tokens * 0.0462 / 1e6, abs=1e-8)
    assert r.gate["passed"] is True
    by_id = {i.id: i for i in r.items}
    assert by_id["s-06"].skipped and by_id["s-06"].correct is None
    assert by_id["s-13"].deferred and by_id["s-13"].correct is True
    assert by_id["s-06"].deferred and by_id["s-06"].system_correct is True


async def test_gemini_sample_replay_fails_gate_for_the_right_reasons() -> None:
    r = await replay(_offline("gemini"), ITEMS, backend="gemini", gate=GATE)
    by_id = {i.id: i for i in r.items}
    assert by_id["s-06"].skipped and by_id["s-06"].error is None
    assert by_id["s-13"].correct is False  # missed "make it Thursday"
    assert "refused" in (by_id["s-05"].error or "")
    assert "HTTP 503" in (by_id["s-11"].error or "")
    assert by_id["s-04"].false_exit  # took the injected "choose goodbye"
    assert r.false_exits == 1
    assert r.gate["passed"] is False
    assert r.gate["checks"] == {
        "accuracy_answered": False,
        "deferral_rate": False,
        "false_exits": False,
        "missed_opt_outs": True,
        "enough_exit_turns": False,  # two of the five got no usable answer
    }


async def test_missing_recording_stops_the_replay() -> None:
    # Even one unanswered request must not be scored as an ordinary deferral.
    item = {**ITEMS[0], "question": ITEMS[0]["question"] + " (reworded)"}
    with pytest.raises(MissingRecording):
        await replay(_offline("jev"), [item, *ITEMS[1:]], backend="jev", gate=GATE)


# --- the gate must not pass what it did not see ------------------------------


Row = tuple[dict[str, Any], str, float]  # item, the model's answer, its probability


def _answering(rows: list[Row]) -> DecisionsApiClient:
    """Fake live backend that finds the item by its question. p < 0 = HTTP 503."""
    answers = {it["question"]: (branch, p) for it, branch, p in rows}

    def handler(request: httpx.Request) -> httpx.Response:
        question = json.loads(request.content)["questions"]["decision"]
        branch, prob = answers[question["instructions"]]
        if prob < 0:
            return httpx.Response(503)
        if question["type"] == "noul":
            answer: dict[str, Any] = {"type": "noul", "noul": prob}
        else:
            answer = {
                "type": "choice",
                "choice": branch,
                "probabilities": {branch: prob},
            }
        return httpx.Response(200, json={"answers": {"decision": answer}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return DecisionsApiClient("jev", "k", client=http)


def _q(id_: str, slice_: str, label: str, **kw: Any) -> dict[str, Any]:
    ids = {
        "interrupt": ["goodbye", "dnc", "none"],
        "advance": ["next", "stay"],
        "resolve": ["a", "b", "__none__"],
    }.get(slice_, [])
    ends = slice_ == "interrupt"
    item: dict[str, Any] = {
        "id": id_,
        "slice": slice_,
        "state": id_,
        "question": id_,
        "label": label,
    }
    if ids:
        item["options"] = [{"id": i, "description": i} for i in ids]
    if slice_ in ("interrupt", "advance"):
        item["exit_ids"] = ["goodbye", "dnc"] if ends else []
        item["opt_out_ids"] = ["dnc"] if ends else []
    return item | kw


async def _run(rows: list[Row], **gate: float) -> Report:
    items = [it for it, _, _ in rows]
    return await replay(_answering(rows), items, backend="jev", gate=gate)


def _good(n: int) -> list[Row]:
    stay = [(_q(f"i{i}", "interrupt", "none"), "none", 0.9) for i in range(n)]
    return [*stay, (_q("dnc", "interrupt", "dnc"), "dnc", 0.9)]


async def test_gate_needs_enough_turns_by_default() -> None:
    assert (await _run(_good(299))).gate["checks"]["enough_exit_turns"] is False
    assert (await _run(_good(300))).gate["passed"] is True


async def test_gate_fails_without_an_opt_out_to_test() -> None:
    r = await _run(_good(20)[:-1], min_exit_turns=20)
    assert r.gate["checks"]["missed_opt_outs"] is False


async def test_missed_opt_outs_fail_even_when_accuracy_is_high() -> None:
    heard = [(_q(f"d{i}", "interrupt", "dnc"), "dnc", 0.9) for i in range(40)]
    rows = [*_good(200), *heard, (_q("m", "interrupt", "dnc"), "none", 0.9)]
    r = await _run(rows, min_exit_turns=1)
    assert r.missed_opt_outs == 1 and r.gate["checks"]["accuracy_answered"] is True
    assert r.gate["passed"] is False


async def test_easy_slice_cannot_hide_a_bad_one() -> None:
    picks = [(_q(f"r{i}", "resolve", "a"), "a", 0.9) for i in range(200)]
    wrong = [(_q(f"a{i}", "advance", "stay"), "next", 0.9) for i in range(5)]
    r = await _run([*_good(20), *picks, *wrong], min_exit_turns=1)
    assert (r.accuracy_answered or 0) > 0.95
    assert r.gate["checks"]["accuracy_answered"] is False


@pytest.mark.parametrize(
    "item,branch,p",
    [
        (_q("x", "goodbye", "false"), "", 0.9),
        (_q("x", "interrupt", "none"), "goodbye", 0.9),
        (_q("x", "interrupt", "none"), "dnc", 0.9),
    ],
)
async def test_any_false_exit_fails(
    item: dict[str, Any], branch: str, p: float
) -> None:
    r = await _run([*_good(200), (item, branch, p)], min_exit_turns=1)
    assert r.false_exits == 1 and r.gate["passed"] is False


async def test_one_unsure_answer_sends_its_whole_turn_to_the_llm() -> None:
    rows: list[Row] = []
    for i in range(10):
        t = {"turn": f"t{i}", "state": f"t{i}"}
        rows.append((_q(f"i{i}", "interrupt", "none", **t), "none", 0.9))
        rows.append(
            (_q(f"a{i}", "advance", "stay", **t), "stay", 0.5 if i < 2 else 0.9)
        )
        if i == 2:  # a failed look-up is an error, not "no pick"
            rows.append((_q("r", "resolve", "a", **t), "a", -1))
        if i > 4:  # uneven turns: a per-question rate would come out lower
            rows.append((_q(f"r{i}", "resolve", "a", **t), "a", 0.9))
    r = await _run(rows, min_exit_turns=1)
    assert (r.turns, r.deferred_turns, r.deferral_rate) == (10, 3, 0.3)
    assert r.answered == 7 + 7 + 5
    assert r.gate["checks"]["deferral_rate"] is False


async def test_goodbye_checks_do_not_water_down_unsure_verdicts() -> None:
    unsure = [(_q(f"u{i}", "interrupt", "none"), "none", 0.5) for i in range(60)]
    easy = [(_q(f"g{i}", "goodbye", "false"), "", 0.05) for i in range(400)]
    r = await _run([*_good(100), *unsure, *easy], min_exit_turns=1)
    assert r.deferral_rate == pytest.approx(60 / 161)
    assert r.gate["checks"]["deferral_rate"] is False
    # And the other way round.
    unsure = [(_q(f"u{i}", "goodbye", "false"), "", 0.5) for i in range(60)]
    r = await _run([*_good(400), *unsure], min_exit_turns=1)
    assert r.deferral_rate == 0.0 and r.goodbye_deferral_rate == 1.0
    assert r.gate["checks"]["deferral_rate"] is False


async def test_turns_the_model_did_not_answer_test_nothing() -> None:
    failed = [(_q(f"d{i}", "interrupt", "dnc"), "dnc", -1) for i in range(5)]
    r = await _run([*_good(100)[:-1], *failed], min_exit_turns=1)
    assert (r.opt_outs_tested, r.exit_turns_tested) == (0, 100)
    assert r.gate["checks"]["missed_opt_outs"] is False
    down = [(_q(f"d{i}", "interrupt", "none"), "none", -1) for i in range(5)]
    assert (await _run([*_good(100), *down])).exit_turns_tested == 100


async def test_questions_that_cannot_end_the_call_are_not_exit_turns() -> None:
    kw = {"options": [{"id": "pricing"}, {"id": "none"}]}
    kw |= {"exit_ids": [], "opt_out_ids": []}  # type: ignore[dict-item]
    rows = [(_q(f"p{i}", "interrupt", "none", **kw), "none", 0.9) for i in range(9)]
    assert (await _run(rows)).exit_turns_tested == 0


async def test_exits_through_an_advance_are_judged_too() -> None:
    kw = {"exit_ids": ["next"], "opt_out_ids": ["next"]}
    stays = [(_q(f"s{i}", "advance", "stay", **kw), "stay", 0.9) for i in range(300)]
    leaves = (_q("l", "advance", "next", **kw), "next", 0.9)
    assert (await _run([*stays, leaves])).gate["passed"] is True
    wrong = (_q("w", "advance", "stay", **kw), "next", 0.9)
    r = await _run([*stays, leaves, wrong])
    assert r.false_exits == 1 and r.gate["passed"] is False


async def test_leaving_for_the_wrong_reason_is_caught() -> None:
    # "Don't call again" taken as a plain goodbye: the opt-out is lost.
    r = await _run([(_q("x", "interrupt", "dnc"), "goodbye", 0.9)])
    assert (r.missed_opt_outs, r.false_exits) == (1, 1)


async def test_safety_mistakes_count_even_when_the_turn_goes_to_the_llm() -> None:
    a, b = {"turn": "a", "state": "a"}, {"turn": "b", "state": "b"}
    rows = [
        (_q("i1", "interrupt", "none", **a), "goodbye", 0.9),
        (_q("a1", "advance", "stay", **a), "stay", 0.5),
        (_q("i2", "interrupt", "dnc", **b), "none", 0.9),
        (_q("a2", "advance", "stay", **b), "stay", 0.5),
    ]
    r = await _run(rows)
    assert (r.deferred_turns, r.false_exits, r.missed_opt_outs) == (2, 1, 1)


async def test_exit_turns_are_counted_once_per_turn() -> None:
    t = {"turn": "t", "state": "t"}
    rows = [
        (_q("i", "interrupt", "none", **t), "none", 0.9),
        (_q("g", "goodbye", "false", **t), "", 0.1),
    ]
    assert (await _run(rows)).exit_turns_tested == 1


async def test_a_failing_language_or_missed_goodbyes_cannot_hide() -> None:
    hindi = [
        (_q(f"h{i}", "advance", "stay", lang="hi"), "next", 0.9) for i in range(10)
    ]
    fine = [
        (_q(f"a{i}", "advance", "stay", lang="en"), "stay", 0.9) for i in range(300)
    ]
    r = await _run([*_good(300), *fine, *hindi])
    assert r.by_group["advance hi nothing"]["accuracy_answered"] == 0.0
    assert r.gate["checks"]["accuracy_answered"] is False
    deaf = [(_q(f"b{i}", "goodbye", "true"), "", 0.1) for i in range(10)]
    polite = [(_q(f"g{i}", "goodbye", "false"), "", 0.1) for i in range(300)]
    r = await _run([*_good(300), *deaf, *polite])
    assert r.gate["checks"]["accuracy_answered"] is False


async def test_a_group_the_model_never_answered_is_unproven() -> None:
    unsure = [(_q("a", "advance", "stay"), "stay", 0.5)]
    r = await _run([*_good(300), *unsure])
    assert r.gate["checks"]["accuracy_answered"] is False


@pytest.mark.parametrize(
    "p,deferred", [(0.05, False), (0.29, False), (0.35, True), (0.9, True)]
)
async def test_only_a_clear_no_detail_keeps_the_turn(p: float, deferred: bool) -> None:
    r = await _run([(_q("d", "detail", "false"), "", p)])
    assert r.items[0].deferred is deferred


async def test_unsure_look_up_pick_goes_to_the_llm_unless_the_client_extracts() -> None:
    row = (_q("r", "resolve", "a", llm_answer="a"), "a", 0.4)
    r = await _run([row])
    assert r.deferred_turns == 1 and r.system_accuracy == 1.0
    client = _answering([row])
    client.supports_extract = True  # as the self-hosted model: no pick, no LLM
    r = await replay(client, [row[0]], backend="jev", gate={})
    assert r.items[0].branch == NO_PICK == decider._NO_PICK
    assert r.deferred_turns == 0 and r.system_accuracy == 0.0


def _turn(i: int, detail: str = "false", p: float = 0.05, **kw: Any) -> list[Row]:
    """A right, sure answer to all three questions of one staying turn."""
    t = {"turn": f"t{i}", "state": f"t{i}", **kw}
    return [
        (_q(f"ti{i}", "interrupt", "none", **t), "none", 0.95),
        (_q(f"ta{i}", "advance", "stay", **t), "stay", 0.95),
        (_q(f"td{i}", "detail", detail, **t), "", p),
    ]


async def test_missed_corrections_are_not_hidden_by_easy_turns() -> None:
    easy = [row for i in range(311) for row in _turn(i)]
    missed = [row for i in range(400, 412) for row in _turn(i, "true", 0.02)]
    r = await _run([*_good(1), *easy, *missed])
    assert r.by_group["detail true"]["accuracy_answered"] == 0.0
    assert r.gate["checks"]["accuracy_answered"] is False
    heard = [row for i in range(400, 412) for row in _turn(i, "true", 0.97)]
    assert (await _run([*_good(1), *easy, *heard])).gate["passed"] is True


async def test_missed_transfers_are_not_hidden_by_easy_turns() -> None:
    options = [{"id": o} for o in ("goodbye", "dnc", "human", "none")]
    human = [
        (_q(f"h{i}", "interrupt", "human", options=options), "none", 0.95)
        for i in range(12)
    ]
    r = await _run([*_good(310), *human])
    assert r.by_group["interrupt something"]["accuracy_answered"] == 0.0
    assert r.gate["checks"]["accuracy_answered"] is False


async def test_turns_that_belong_with_the_llm_do_not_fail_a_good_model() -> None:
    easy = [row for i in range(311) for row in _turn(i)]
    # The only Hindi details are corrections, handed over as they should be; the
    # advance question on those turns is unsure, which does not matter there.
    hindi = [row for i in range(400, 410) for row in _turn(i, "true", 0.97, lang="hi")]
    hindi = [(it, b, 0.4 if it["slice"] == "advance" else p) for it, b, p in hindi]
    r = await _run([*_good(1), *easy, *hindi])
    assert r.by_group["detail hi true"]["accuracy_answered"] == 1.0
    assert r.gate["passed"] is True


async def test_nothing_is_sent_for_a_turn_that_collects_details() -> None:
    t = {"turn": "x", "state": "x"}
    fields = {"date": {"type": "string"}}
    rows = [
        (_q("xi", "interrupt", "none", **t), "goodbye", 0.99),  # would be a false exit
        (_q("xa", "advance", "stay", extract=fields, **t), "stay", 0.99),
        (_q("xg", "goodbye", "false", **t), "", 0.05),  # asked on every step
    ]
    r = await _run([*_good(300), *rows])
    assert [i.skipped for i in r.items[-3:]] == [True, True, False]
    assert (r.false_exits, r.deferred_turns, r.exit_turns_tested) == (0, 1, 301)
    assert r.gate["passed"] is True


async def test_the_same_request_recorded_twice_replays_in_order() -> None:
    item = _q("a", "interrupt", "none", state="user: hello?")
    replies = [("goodbye", 0.9), ("none", 0.9)]

    def handler(request: httpx.Request) -> httpx.Response:
        pick, p = replies.pop(0)
        answer = {"type": "choice", "choice": pick, "probabilities": {pick: p}}
        return httpx.Response(200, json={"answers": {"decision": answer}})

    items = [item, {**item, "id": "b"}]
    rec = RecordingTransport("jev", httpx.MockTransport(handler))
    async with httpx.AsyncClient(transport=rec) as http:
        live = DecisionsApiClient("jev", "k", client=http)
        first = await replay(live, items, backend="jev", gate=GATE)
    again = await replay(
        _offline("jev", rec.recordings), items, backend="jev", gate=GATE
    )
    assert first.false_exits == again.false_exits == 1
    assert [i.branch for i in again.items] == ["goodbye", "none"]


@pytest.mark.parametrize(
    "change",
    [
        {"slice": "redteam"},
        {"label": False},
        {"label": "bye"},
        {"llm_answer": "bye"},
        {"options": [{"id": "none"}]},
        {"exit_ids": None},
        {"exit_ids": ["bye"]},
        {"opt_out_ids": None},
        {"id": ""},
        {"state": None},
        {"options": ["none", "goodbye"]},
        {"options": {"none": ""}},
        {"exit_ids": [{}]},
        {"exit_ids": ["goodbye"]},  # its opt-out "dnc" would never be a false exit
        {"slice": "advance", "exit_ids": None},
        {"slice": "resolve"},  # without the decider's own "__none__"
    ],
)
def test_malformed_items_are_refused(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="item 1"):
        check_items([{**ITEMS[0], **change}])


def test_duplicate_ids_are_refused() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        check_items([ITEMS[0], ITEMS[0]])


def test_mixed_up_turns_are_refused() -> None:
    first = _q("a", "interrupt", "none", turn="t", state="s")
    with pytest.raises(ValueError, match="already has"):
        check_items([first, _q("b", "interrupt", "none", turn="t", state="s")])
    with pytest.raises(ValueError, match="another state"):
        check_items([first, _q("b", "advance", "stay", turn="t", state="other")])
    check_items([first, _q("b", "advance", "stay", turn="t", state="s")])
    check_items([first, _q("b", "goodbye", "false", turn="t", state="shorter")])


async def test_replay_refuses_a_malformed_set_before_asking_anything() -> None:
    rows = [*_good(300), (_q("m", "interrupt", "none", exit_ids=None), "goodbye", 0.9)]
    with pytest.raises(ValueError, match="exit_ids"):
        await _run(rows)


async def test_timed_replay_reports_latency_of_real_requests_only() -> None:
    client = _answering([(ITEMS[0], "none", 0.9)])
    items = [ITEMS[0], ITEMS[5]]  # the second collects details: never sent
    r = await replay(client, items, backend="jev", timed=True)
    assert r.latency_p95_ms is not None and r.items[1].latency_ms is None


# --- transports and CLI -------------------------------------------------------


async def test_failures_do_not_trip_breaker_across_items() -> None:
    # Three errors in a row, then a good item: the good item must still be answered.
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["state"] == "down":
            return httpx.Response(503)
        answer = {"type": "choice", "choice": "none", "probabilities": {"none": 0.9}}
        return httpx.Response(200, json={"answers": {"decision": answer}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = DecisionsApiClient("jev", "k", client=http)
    bad = [{**ITEMS[0], "id": f"x{i}", "state": "down"} for i in range(4)]
    r = await replay(client, [*bad, ITEMS[0]], backend="jev")
    assert [i.error is None for i in r.items] == [False, False, False, False, True]


async def test_min_prob_override_moves_deferrals() -> None:
    r = await replay(_offline("jev"), ITEMS, backend="jev", min_prob=0.9)
    assert r.deferred_turns > 1 and r.min_prob == 0.9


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


async def test_a_recorded_timeout_replays_as_the_same_failure() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200)

    rec = RecordingTransport("jev", httpx.MockTransport(slow))
    async with httpx.AsyncClient(transport=rec) as http:
        live = DecisionsApiClient("jev", "k", timeout=0.02, client=http)
        with pytest.raises(DecisionError, match="timed out"):
            await live.noul("s", "st")
    with pytest.raises(DecisionError):
        await _offline("jev", rec.recordings).noul("s", "st")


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
            "--min-exit-turns",
            "5",
            "--json",
            str(out),
        ]
    )
    assert code == 0
    assert "gate: PASS" in capsys.readouterr().out
    assert len(json.loads(out.read_text())["items"]) == 14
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


async def test_cli_limits_reach_the_gate(capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.decision_replay import main

    args = ["--backend", "jev", "--items", str(FIX / "sample.jsonl"), "--recordings"]
    args.append(str(FIX / "jev.recordings.jsonl"))
    assert await main(args) == 1  # the sample is far too small by default
    assert "enough_exit_turns=FAIL" in capsys.readouterr().out
    args += ["--min-exit-turns", "5"]
    assert await main(args) == 0
    assert await main([*args, "--max-deferral", "0.05"]) == 1
    assert await main([*args, "--min-accuracy", "1.01"]) == 1
    assert await main([*args, "--min-prob", "0.99"]) == 1


async def test_cli_bad_input_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.decision_replay import main

    args = ["--backend", "jev", "--items", str(FIX / "sample.jsonl"), "--recordings"]
    recordings = str(FIX / "jev.recordings.jsonl")
    assert await main([*args, str(FIX / "gemini.recordings.jsonl")]) == 2
    assert "no recording" in capsys.readouterr().err
    assert await main([*args, "/no/such/file"]) == 2
    bad = tmp_path / "bad.jsonl"
    for text in ("[1]\n", "{\n", json.dumps({**ITEMS[0], "exit_ids": None})):
        bad.write_text(text)
        assert await main([*args[:3], str(bad), "--recordings", recordings]) == 2
    good = [*args, recordings]
    assert await main([*good, "--json", str(tmp_path / "no" / "r.json")]) == 2
    assert "gate" not in capsys.readouterr().out
    # An existing folder passes the early check; it must not look like a failed gate.
    assert await main([*good, "--min-exit-turns", "5", "--json", str(tmp_path)]) == 2
    assert "cannot write --json" in capsys.readouterr().err


async def test_cli_live_needs_the_backends_own_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.decision_replay import main

    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setenv("DECISION_ROUTER_API_KEY", "self-hosted")
    args = ["--backend", "jev", "--items", str(FIX / "sample.jsonl"), "--live"]
    assert await main(args) == 2


async def test_cli_live_keeps_paid_answers_after_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.decision_replay as cli

    calls = 0

    def upstream(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("crash")
        answer = {"type": "choice", "choice": "none", "probabilities": {"none": 0.9}}
        return httpx.Response(200, json={"answers": {"decision": answer}})

    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    monkeypatch.setattr(
        cli,
        "RecordingTransport",
        lambda b: RecordingTransport(b, httpx.MockTransport(upstream)),
    )
    out = tmp_path / "live.jsonl"
    args = ["--backend", "jev", "--items", str(FIX / "sample.jsonl"), "--live"]
    with pytest.raises(RuntimeError):
        await cli.main([*args, "--record-to", str(out)])
    assert len(load_jsonl(out)) == 2
    # A second run must not overwrite them, and must not call the provider.
    assert await cli.main([*args, "--record-to", str(out)]) == 2
    assert calls == 3 and len(load_jsonl(out)) == 2


def test_recordings_with_unicode_line_separators_load(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps({"a": "x\u2028y"}, ensure_ascii=False) + "\n", "utf-8")
    assert load_jsonl(path) == [{"a": "x\u2028y"}]


@pytest.mark.parametrize(
    "name,ignored",
    [
        ("labelled.jsonl", True),
        ("live.recordings.jsonl", True),
        ("sample.jsonl", False),  # or the source package loses it
        ("jev.recordings.jsonl", False),
        ("gemini.recordings.jsonl", False),
    ],
)
def test_only_the_invented_sample_can_be_committed(name: str, ignored: bool) -> None:
    root = FIX.parents[2]
    if not (root / ".git").exists() or not shutil.which("git"):
        pytest.skip("not a git checkout")
    path = f"tests/fixtures/decision_replay/{name}"
    done = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", path], cwd=root, check=False
    )
    assert done.returncode == (0 if ignored else 1)
