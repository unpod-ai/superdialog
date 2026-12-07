"""Pass rules (Accuracy and Experience) and pass@k / pass^k reliability."""

from math import comb
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .metrics import MetricScore

Transport = Literal["text", "sbc_mulaw"]

ACCURACY = ("task_completion", "faithfulness", "speech_fidelity")
EXPERIENCE = ("progression", "turn_taking", "conciseness")
AUDIO_ONLY = frozenset({"speech_fidelity", "turn_taking"})


class PassThresholds(BaseModel):
    """Minimum normalised score per metric; override any of them per run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_completion: float = 1.0
    faithfulness: float = 0.5
    speech_fidelity: float = 0.95
    progression: float = 0.5
    turn_taking: float = 0.8
    conciseness: float = 0.5


class PassDecision(BaseModel):
    """Whether one episode passed, and which checks failed."""

    model_config = ConfigDict(frozen=True)

    accuracy: bool
    experience: bool
    failed: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Both the Accuracy and the Experience rule hold."""
        return self.accuracy and self.experience


def decide(
    scores: dict[str, MetricScore],
    transport: Transport,
    thresholds: PassThresholds | None = None,
) -> PassDecision:
    """Apply the pass rules to one episode's metric scores.

    Audio-only metrics don't apply to text. A skipped metric (e.g. the task
    at grade C) is left out; an errored or missing one fails its rule.
    """
    limits = thresholds or PassThresholds()
    failed = tuple(
        name
        for name in ACCURACY + EXPERIENCE
        if not (transport == "text" and name in AUDIO_ONLY)
        and not _meets(scores.get(name), getattr(limits, name))
    )
    return PassDecision(
        accuracy=not any(n in ACCURACY for n in failed),
        experience=not any(n in EXPERIENCE for n in failed),
        failed=failed,
    )


def _meets(score: MetricScore | None, threshold: float) -> bool:
    if score is not None and score.skipped:
        return True
    return score is not None and score.score is not None and score.score >= threshold


# Ported from ServiceNow EVA (MIT) src/eva/utils/pass_at_k.py@d52de21:
# compute_pass_at_k and compute_pass_power_k, unchanged.


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """pass@k = 1 - C(n-c, k) / C(n, k): at least 1 of k draws passes."""
    _check(n, c, k)
    if k == 0 or n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def compute_pass_power_k(n: int, c: int, k: int) -> float:
    """pass^k = C(c, k) / C(n, k): all k draws pass."""
    _check(n, c, k)
    if k == 0:
        return 1.0
    if c < k:
        return 0.0
    return comb(c, k) / comb(n, k)


def _check(n: int, c: int, k: int) -> None:
    if k < 0 or n < 0 or c < 0:
        raise ValueError(f"All values must be non-negative: n={n}, c={c}, k={k}")
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed n ({n})")
    if c > n:
        raise ValueError(f"c ({c}) cannot exceed n ({n})")


# End of the EVA port.


class Reliability(BaseModel):
    """pass@k and pass^k over a scenario's valid trials.

    Both are ``None`` when fewer than ``k`` trials were valid, as in EVA.
    """

    model_config = ConfigDict(frozen=True)

    n: int
    c: int
    k: int
    pass_at_k: float | None
    pass_power_k: float | None


def reliability(passed: list[bool], k: int) -> Reliability:
    """pass@k / pass^k from the pass flags of the valid trials."""
    n, c = len(passed), sum(passed)
    if n < k:
        return Reliability(n=n, c=c, k=k, pass_at_k=None, pass_power_k=None)
    return Reliability(
        n=n,
        c=c,
        k=k,
        pass_at_k=compute_pass_at_k(n, c, k),
        pass_power_k=compute_pass_power_k(n, c, k),
    )
