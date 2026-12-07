"""Pass rules, pass@k / pass^k and the stored reward."""

import pytest

from superdialog.voiceenv.metrics import MetricScore
from superdialog.voiceenv.rewards import WEIGHTS, efficiency, reward
from superdialog.voiceenv.rules import (
    PassThresholds,
    compute_pass_at_k,
    compute_pass_power_k,
    decide,
    reliability,
)


def _scores(**values: float | None) -> dict[str, MetricScore]:
    base = {"task_completion": 1.0, "faithfulness": 1.0, "progression": 1.0}
    base |= {"conciseness": 1.0}
    base |= values
    return {
        name: MetricScore(name=name, score=v)
        if v is not None
        else MetricScore(name=name, skipped=True)
        for name, v in base.items()
    }


# --- Pass rules ------------------------------------------------------------


def test_text_episode_skips_audio_thresholds() -> None:
    decision = decide(_scores(), "text")
    assert decision.passed and decision.failed == ()


def test_audio_episode_needs_audio_metrics() -> None:
    decision = decide(_scores(), "sbc_mulaw")
    assert decision.failed == ("speech_fidelity", "turn_taking")
    assert not decision.accuracy and not decision.experience


def test_accuracy_and_experience_split() -> None:
    decision = decide(_scores(faithfulness=0.0), "text")
    assert not decision.accuracy and decision.experience
    decision = decide(_scores(conciseness=0.0), "text")
    assert decision.accuracy and not decision.experience
    assert not decision.passed


def test_thresholds_are_inclusive_and_configurable() -> None:
    assert decide(_scores(faithfulness=0.5), "text").accuracy
    strict = PassThresholds(faithfulness=0.9)
    assert not decide(_scores(faithfulness=0.5), "text", strict).accuracy


def test_grade_c_task_is_excluded() -> None:
    assert decide(_scores(task_completion=None), "text").accuracy


def test_errored_or_missing_metric_fails() -> None:
    scores = _scores()
    scores["progression"] = MetricScore(name="progression", error="judge down")
    assert decide(scores, "text").failed == ("progression",)
    del scores["progression"]
    assert decide(scores, "text").failed == ("progression",)


def test_unknown_threshold_is_rejected() -> None:
    with pytest.raises(ValueError):
        PassThresholds(latency=1)  # type: ignore[call-arg]


# --- pass@k (EVA port) -----------------------------------------------------


def test_two_of_three_trials() -> None:
    rel = reliability([True, False, True], 3)
    assert rel.pass_at_k == 1.0  # pass@3 true
    assert rel.pass_power_k == 0.0  # pass^3 false


def test_all_trials_pass() -> None:
    rel = reliability([True] * 3, 3)
    assert rel.pass_at_k == rel.pass_power_k == 1.0


def test_fewer_valid_trials_than_k() -> None:
    rel = reliability([True, True], 3)
    assert rel.pass_at_k is None and rel.pass_power_k is None
    assert (rel.n, rel.c) == (2, 2)


@pytest.mark.parametrize(
    ("n", "c", "k", "at", "power"),
    [
        (5, 2, 2, 1 - 3 / 10, 1 / 10),
        (5, 0, 1, 0.0, 0.0),
        (5, 5, 5, 1.0, 1.0),
        (4, 2, 0, 1.0, 1.0),
    ],
)
def test_eva_formulas(n: int, c: int, k: int, at: float, power: float) -> None:
    assert compute_pass_at_k(n, c, k) == pytest.approx(at)
    assert compute_pass_power_k(n, c, k) == pytest.approx(power)


@pytest.mark.parametrize(("n", "c", "k"), [(2, 1, 3), (2, 3, 1), (-1, 0, 0)])
def test_eva_formulas_reject_bad_input(n: int, c: int, k: int) -> None:
    with pytest.raises(ValueError):
        compute_pass_at_k(n, c, k)
    with pytest.raises(ValueError):
        compute_pass_power_k(n, c, k)


# --- Reward ----------------------------------------------------------------


def test_weights_sum_to_one() -> None:
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)


def test_full_vector_scalar() -> None:
    r = reward({k: 1.0 for k in WEIGHTS})
    assert r.scalar == pytest.approx(1.0) and r.trainable


def test_text_reward_reweights_present_components() -> None:
    r = reward({"task_state": 1.0, "tool_correctness": 0.0, "efficiency": 1.0})
    expected = (0.55 + 0.05) / (0.55 + 0.15 + 0.05)
    assert r.scalar == pytest.approx(expected)
    assert r.vector["turn_taking"] is None


def test_hard_violation_reward() -> None:
    r = reward({"task_state": 1.0}, ("claims_booking_without_receipt",))
    assert r.scalar == -1.0
    assert r.trainable is False
    assert r.hard_violations == ("claims_booking_without_receipt",)


def test_empty_vector_is_not_trainable() -> None:
    r = reward({"task_state": None})
    assert r.scalar == 0.0 and not r.trainable


def test_unknown_component() -> None:
    with pytest.raises(ValueError, match="bogus"):
        reward({"bogus": 1.0})


@pytest.mark.parametrize(
    ("turns", "budget", "expected"),
    [(1, 10, 1.0), (6, 10, 0.5), (20, 10, 0.0), (0, 10, 0.0)],
)
def test_efficiency(turns: int, budget: int, expected: float) -> None:
    assert efficiency(turns, budget) == pytest.approx(expected)
