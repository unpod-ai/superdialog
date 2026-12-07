"""The stored reward: a per-component vector and one weighted scalar.

Stored only; nothing trains on it in this change.
"""

from pydantic import BaseModel, ConfigDict

WEIGHTS: dict[str, float] = {
    "task_state": 0.55,
    "tool_correctness": 0.15,
    "soft_policy": 0.10,
    "turn_taking": 0.10,
    "latency": 0.05,
    "efficiency": 0.05,
}

HARD_VIOLATION_SCALAR = -1.0


class Reward(BaseModel):
    """Components in 0-1 (``None`` when the transport or grade lacks one).

    The scalar re-weights over the components present, so a text episode
    with no audio components still spans 0-1. A hard policy violation
    stores -1 and is never trainable.
    """

    model_config = ConfigDict(frozen=True)

    vector: dict[str, float | None]
    scalar: float
    trainable: bool
    hard_violations: tuple[str, ...] = ()


def efficiency(turns: int, max_turns: int) -> float:
    """1 for a one-turn call, falling linearly to 0 at the turn budget."""
    return max(0.0, 1.0 - (turns - 1) / max_turns) if turns > 0 else 0.0


def reward(
    vector: dict[str, float | None], hard_violations: tuple[str, ...] = ()
) -> Reward:
    """Weigh ``vector`` (keys from :data:`WEIGHTS`) into the stored reward."""
    unknown = set(vector) - set(WEIGHTS)
    if unknown:
        raise ValueError(f"unknown reward components {sorted(unknown)}")
    full = {name: vector.get(name) for name in WEIGHTS}
    if hard_violations:
        return Reward(
            vector=full,
            scalar=HARD_VIOLATION_SCALAR,
            trainable=False,
            hard_violations=hard_violations,
        )
    present = {k: v for k, v in full.items() if v is not None}
    total = sum(WEIGHTS[k] for k in present)
    scalar = sum(WEIGHTS[k] * v for k, v in present.items()) / total if total else 0.0
    return Reward(vector=full, scalar=scalar, trainable=bool(present))
