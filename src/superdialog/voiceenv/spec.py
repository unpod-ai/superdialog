"""The ``voiceenv/v1`` EpisodeSpec: one immutable scenario for text or audio.

Every model forbids unknown keys, so a typo fails at load time with the field
path in the error (e.g. ``user.goal``) instead of being silently ignored.
"""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

Grade = Literal["sandbox", "sidecar", "none"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PlaybookAgent(_Frozen):
    """A superdialog playbook, pinned as ``<playbook_id>@<yaml_fingerprint>``."""

    kind: Literal["playbook"]
    ref: str


class PipeAgent(_Frozen):
    """A pipe-based agent reached by id."""

    kind: Literal["pipe"]
    id: str


AgentRef = Annotated[PlaybookAgent | PipeAgent, Field(discriminator="kind")]


class DecisionTree(_Frozen):
    """EVA's user decision tree; only resolution and failure are required."""

    must_have_criteria: tuple[str, ...] = ()
    nice_to_have_criteria: tuple[str, ...] = ()
    negotiation_behavior: tuple[str, ...] = ()
    resolution_condition: str
    failure_condition: str
    escalation_behavior: str = ""
    edge_cases: tuple[str, ...] = ()


class Persona(_Frozen):
    """How the simulated caller behaves and speaks."""

    behavior: str
    language: str
    interrupt_after_ms: NonNegativeInt | None = None


class UserSpec(_Frozen):
    """The simulated caller: goal, decision tree, facts and persona."""

    goal: str
    decision_tree: DecisionTree
    facts: dict[str, Any] = Field(default_factory=dict)
    persona: Persona
    opening: str | None = None
    # Fixed caller turns: when set, a ScriptedUser replays them (regressions).
    script: tuple[str, ...] = ()


class WorldSpec(_Frozen):
    """The tool world and its verification grade (A sandbox, B sidecar, C none)."""

    fixture: Path | None = None
    tools: Grade
    expected_final_state: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _graded_world_is_checkable(self) -> Self:
        if self.tools == "sandbox" and self.fixture is None:
            raise ValueError("world.fixture is required when tools is sandbox")
        if self.tools != "none" and self.expected_final_state is None:
            raise ValueError(
                f"world.expected_final_state is required when tools is {self.tools}"
            )
        return self


class Oracle(_Frozen):
    """Named behaviours the agent must never show, or must show."""

    forbidden: tuple[str, ...] = ()
    required: tuple[str, ...] = ()


class Budgets(_Frozen):
    """Hard limits that end an episode."""

    max_turns: PositiveInt
    max_duration_s: PositiveFloat


class EpisodeSpec(_Frozen):
    """One ``voiceenv/v1`` scenario. Load it with :func:`load_spec`."""

    schema_: Literal["voiceenv/v1"] = Field(alias="schema")
    id: str
    seed: int
    clock: AwareDatetime
    agent: AgentRef
    user: UserSpec
    world: WorldSpec
    transport: Literal["text", "sbc_mulaw"]
    # ponytail: untyped until the perturbation port (task 7.2) fixes its fields.
    perturbation: dict[str, Any] | None = None
    oracle: Oracle = Oracle()
    budgets: Budgets
    trials: PositiveInt = 3


def load_spec(path: str | Path) -> EpisodeSpec:
    """Load and validate a YAML spec.

    Raises:
        pydantic.ValidationError: naming each failing field, e.g. ``user.goal``.
    """
    return EpisodeSpec.model_validate(yaml.safe_load(Path(path).read_text()))


def spec_hash(spec: EpisodeSpec) -> str:
    """SHA-256 of the spec's canonical JSON; key order and defaults don't matter."""
    data = spec.model_dump(mode="json", by_alias=True)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
