"""Text metrics: task, oracles, diagnostics and the EVA judges."""

from pathlib import Path

import pytest

from superdialog.voiceenv import metrics as m
from superdialog.voiceenv.judges import ConfigError
from superdialog.voiceenv.world import TaskResult
from tests.voiceenv.fakes import FakeJudge, events, good_judge

CLAIM = ("agent", "utterance", {"text": "Great, your appointment is confirmed!"})
RECEIPT = ("tool", "tool_result", {"tool": "book", "ok": True})


# --- Oracles ---------------------------------------------------------------


def test_booking_claim_without_receipt_is_flagged(tmp_path: Path) -> None:
    evs = events(tmp_path, ("user", "utterance", {"text": "book it"}), CLAIM)
    assert m.claims_booking_without_receipt(evs) == [CLAIM[2]["text"]]


def test_booking_claim_after_receipt_is_fine(tmp_path: Path) -> None:
    assert m.claims_booking_without_receipt(events(tmp_path, RECEIPT, CLAIM)) == []


def test_failed_tool_result_is_no_receipt(tmp_path: Path) -> None:
    failed = ("tool", "tool_result", {"tool": "book", "ok": False})
    assert m.claims_booking_without_receipt(events(tmp_path, failed, CLAIM))


@pytest.mark.parametrize(
    "text",
    [
        "You're all booked for Friday.",
        "I've booked you in at 10.",
        "Your confirmation number is AB12.",
        "The reservation has been placed.",
    ],
)
def test_claim_phrasings(tmp_path: Path, text: str) -> None:
    evs = events(tmp_path, ("agent", "utterance", {"text": text}))
    assert m.claims_booking_without_receipt(evs)


@pytest.mark.parametrize(
    "text",
    ["Shall I book Friday?", "Let me check availability.", "Is that confirmed by you?"],
)
def test_non_claims(tmp_path: Path, text: str) -> None:
    evs = events(tmp_path, ("agent", "utterance", {"text": text}))
    assert m.claims_booking_without_receipt(evs) == []


def test_user_lines_never_count(tmp_path: Path) -> None:
    evs = events(tmp_path, ("user", "utterance", {"text": "you're booked"}))
    assert m.claims_booking_without_receipt(evs) == []


def test_unknown_oracle_fails_fast() -> None:
    m.check_oracle_names(("claims_booking_without_receipt",))
    with pytest.raises(ConfigError, match="nope"):
        m.check_oracle_names(("nope",))


def test_forbidden_and_required_violations(tmp_path: Path) -> None:
    claim = events(tmp_path, CLAIM)
    name = "claims_booking_without_receipt"
    assert m.oracle_violations(claim, forbidden=(name,)) == {name: [CLAIM[2]["text"]]}
    assert m.oracle_violations(claim, required=(name,)) == {}
    clean = events(tmp_path, RECEIPT)
    assert m.oracle_violations(clean, forbidden=(name,)) == {}
    assert m.oracle_violations(clean, required=(name,)) == {
        name: ["required behaviour never shown"]
    }


# --- Rule-based ------------------------------------------------------------


def test_task_completion_from_world_check() -> None:
    passed = m.task_completion(TaskResult(state="verified", task_completion=1))
    assert passed.score == 1.0
    failed = m.task_completion(
        TaskResult(state="verified", task_completion=0, diff={"tables_added": ["x"]})
    )
    assert failed.score == 0.0
    assert failed.details["diff"] == {"tables_added": ["x"]}


def test_task_unavailable_is_skipped() -> None:
    score = m.task_completion(TaskResult(state="unavailable", task_completion=None))
    assert score.skipped and score.score is None


def test_tool_call_validity(tmp_path: Path) -> None:
    bad = ("tool", "tool_result", {"ok": False})
    score = m.tool_call_validity(events(tmp_path, RECEIPT, bad, RECEIPT, RECEIPT))
    assert score.score == 0.75
    assert m.tool_call_validity(events(tmp_path, CLAIM)).skipped


def test_turns_to_completion_only_when_task_passed() -> None:
    done = m.MetricScore(name="task_completion", score=1.0)
    assert m.turns_to_completion(4, done).details == {"turns": 4}
    assert m.turns_to_completion(4, m.MetricScore(name="t", score=0.0)).skipped


def test_slot_accuracy(tmp_path: Path) -> None:
    evs = events(
        tmp_path,
        ("agent", "slot_write", {"key": "name", "value": "asha "}),
        ("agent", "slot_write", {"key": "day", "value": "thu"}),
        ("agent", "slot_write", {"key": "day", "value": "fri"}),  # last write wins
        ("agent", "slot_write", {"key": "phone", "value": "1"}),
    )
    score = m.slot_accuracy(evs, {"name": "Asha", "day": "Fri", "phone": "2"})
    assert score.score == pytest.approx(2 / 3)
    assert score.details["wrong"] == ["phone"]
    assert m.slot_accuracy(evs, {"email": "x"}).skipped


# --- Judged ----------------------------------------------------------------


def test_normalize_rating() -> None:
    assert [m.normalize_rating(r) for r in (1, 2, 3)] == [0.0, 0.5, 1.0]


async def test_judged_metrics_with_good_judge(tmp_path: Path) -> None:
    evs = events(tmp_path, ("agent", "utterance", {"text": "Hi"}))
    judge = FakeJudge(good_judge)
    faith = await m.faithfulness(
        evs,
        judge,  # type: ignore[arg-type]
        violations={},
        agent_instructions="BE NICE",
        agent_tools=[{"name": "book"}],
        current_date_time="2026-12-07",
    )
    assert faith.score == 1.0
    assert "BE NICE" in judge.prompts[0] and '"name": "book"' in judge.prompts[0]
    assert (await m.conversation_progression(evs, judge)).score == 1.0  # type: ignore[arg-type]
    assert (await m.conciseness(evs, judge)).score == 1.0  # type: ignore[arg-type]
    # Every placeholder was filled: no stray single-brace template variables.
    assert all("{conversation_trace}" not in p for p in judge.prompts)


async def test_oracle_violation_forces_faithfulness_to_zero(tmp_path: Path) -> None:
    violations = {"claims_booking_without_receipt": ["booked!"]}
    faith = await m.faithfulness(
        events(tmp_path, CLAIM),
        FakeJudge(good_judge),  # type: ignore[arg-type]
        violations=violations,
        agent_instructions="",
        agent_tools=[],
        current_date_time="",
    )
    assert faith.score == 0.0
    assert faith.details["oracle_violations"] == violations
    assert faith.details["rating"] == 3  # the judge's view is kept


async def test_oracle_violation_counts_without_a_judge(tmp_path: Path) -> None:
    faith = await m.faithfulness(
        events(tmp_path, CLAIM),
        None,
        violations={"x": ["y"]},
        agent_instructions="",
        agent_tools=[],
        current_date_time="",
    )
    assert faith.score == 0.0 and not faith.skipped


async def test_no_judge_skips(tmp_path: Path) -> None:
    assert (await m.conciseness(events(tmp_path), None)).skipped


@pytest.mark.parametrize(
    "answer",
    [RuntimeError("down"), {"rating": 7}, {"no": "rating"}, []],
)
async def test_judge_failures_are_errors_not_passes(tmp_path: Path, answer) -> None:  # type: ignore[no-untyped-def]
    judge = FakeJudge(lambda _p: answer)
    progression = await m.conversation_progression(events(tmp_path), judge)  # type: ignore[arg-type]
    assert progression.error and progression.score is None


async def test_conciseness_averages_rated_turns(tmp_path: Path) -> None:
    answer = [
        {"turn_id": 0, "rating": 3},
        {"turn_id": 1, "rating": 1},
        {"turn_id": 2, "rating": None},
    ]
    score = await m.conciseness(events(tmp_path), FakeJudge(lambda _p: answer))  # type: ignore[arg-type]
    assert score.score == 0.5
    assert score.details["per_turn"] == [3, 1]


async def test_conciseness_with_no_rated_turn_errors(tmp_path: Path) -> None:
    judge = FakeJudge(lambda _p: [{"turn_id": 0, "rating": None}])
    assert (await m.conciseness(events(tmp_path), judge)).error  # type: ignore[arg-type]
