"""An environment directory: ``env.yaml`` plus the scenario specs beside it.

::

    my-env/
      env.yaml            # EnvConfig
      scenarios/**/*.yaml # voiceenv/v1 EpisodeSpecs
      fixtures/...        # world fixtures, paths relative to the env dir
"""

import importlib
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from .judges import ConfigError
from .rules import PassThresholds
from .spec import EpisodeSpec, load_spec
from .world import Handler

ENV_FILE = "env.yaml"
SCENARIOS_DIR = "scenarios"


class OpenAIEndpoint(BaseModel):
    """An OpenAI-compatible agent (e.g. supervoice ``/v1/chat/completions``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_url: str
    # Name of the env var holding the Bearer token; never the token itself.
    api_key_env: str | None = None


class EnvConfig(BaseModel):
    """How to run this environment's scenarios."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    playbooks: dict[str, Path] = Field(default_factory=dict)
    endpoint: OpenAIEndpoint | None = None
    handlers: str | None = None
    agent_model: str
    director_model: str | None = None
    talker_model: str | None = None
    user_model: str
    user_opts: dict[str, Any] = Field(default_factory=dict)
    judge_model: str | None = None
    allow_same_judge_provider: bool = False
    thresholds: PassThresholds = PassThresholds()
    concurrency: PositiveInt = 20


def load_env(env_dir: str | Path) -> tuple[EnvConfig, list[EpisodeSpec]]:
    """Load ``env.yaml`` and every ``*.yaml`` spec under ``scenarios/``.

    Raises:
        ConfigError: no ``env.yaml``, no scenarios, or duplicate spec ids.
        pydantic.ValidationError: a file fails its schema.
    """
    root = Path(env_dir)
    env_file = root / ENV_FILE
    if not env_file.is_file():
        raise ConfigError(f"{env_file} not found")
    config = EnvConfig.model_validate(yaml.safe_load(env_file.read_text()))
    specs = [load_spec(p) for p in sorted((root / SCENARIOS_DIR).rglob("*.yaml"))]
    if not specs:
        raise ConfigError(f"no scenario specs under {root / SCENARIOS_DIR}")
    ids = [s.id for s in specs]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ConfigError(f"duplicate spec ids: {dupes}")
    return config, specs


def load_handlers(target: str | None) -> dict[tuple[str, str], Handler]:
    """Import a ``module:ATTR`` mapping of ``(METHOD, path)`` to handlers."""
    if target is None:
        return {}
    module, _, attr = target.partition(":")
    if not attr:
        raise ConfigError(f"handlers {target!r} must look like 'module:ATTR'")
    return dict(getattr(importlib.import_module(module), attr))
