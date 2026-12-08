"""``superdialog eval run --env <dir>`` and ``superdialog eval report <run_id>``.

Lives outside ``superdialog.voiceenv`` on purpose: this is where a run is
bound to concrete agents (playbooks via the superdialog adapter, or an
OpenAI-compatible endpoint), which the VoiceEnv core must not know about.
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import anyio
from dotenv import load_dotenv

from superdialog.eval.endpoints.base import ConversationEndpoint
from superdialog.eval.endpoints.openai_client import OpenAICompatEndpoint
from superdialog.llm.resolver import resolve_llm
from superdialog.voiceenv.adapters.superdialog import (
    check_ref,
    playbook_endpoint,
    playbook_tools,
    specs_from_corpus,
)
from superdialog.voiceenv.env import EnvConfig, load_env, load_handlers
from superdialog.voiceenv.judges import ConfigError, Judge, check_judge_provider
from superdialog.voiceenv.runner import (
    RunContext,
    check_specs,
    default_user,
    format_report,
    load_summary,
    run,
)
from superdialog.voiceenv.sim.adaptive import AdaptiveLLMUser
from superdialog.voiceenv.spec import EpisodeSpec, PlaybookAgent
from superdialog.voiceenv.world import World

DEFAULT_OUT = "voiceenv-runs"


def build_context(
    env_dir: Path, config: EnvConfig, specs: list[EpisodeSpec]
) -> RunContext:
    """Bind the env's agents, caller LLM and judge; fail before any episode."""
    agent_models = [
        m for m in (config.agent_model, config.director_model, config.talker_model) if m
    ]
    judge = None
    if config.judge_model:
        check_judge_provider(
            config.judge_model,
            agent_models,
            allow_same=config.allow_same_judge_provider,
        )
        judge = Judge(resolve_llm(config.judge_model))
    for spec in specs:
        if isinstance(spec.agent, PlaybookAgent):
            check_ref(spec.agent.ref, _playbook_path(env_dir, config, spec.agent))
        elif config.endpoint is None:
            raise ConfigError(f"{spec.id}: a pipe agent needs env.yaml endpoint:")
    user_llm = resolve_llm(config.user_model)

    def make_agent(spec: EpisodeSpec, world: World | None) -> ConversationEndpoint:
        if isinstance(spec.agent, PlaybookAgent):
            return playbook_endpoint(
                _playbook_path(env_dir, config, spec.agent),
                agent_model=config.agent_model,
                director_model=config.director_model,
                talker_model=config.talker_model,
                world=world,
            )
        assert config.endpoint is not None  # checked above
        key_env = config.endpoint.api_key_env
        return OpenAICompatEndpoint(
            config.endpoint.base_url,
            model=spec.agent.id,
            session_id=f"voiceenv-{uuid.uuid4().hex[:12]}",
            api_key=os.environ.get(key_env) if key_env else None,
        )

    def instructions(spec: EpisodeSpec) -> str:
        if not isinstance(spec.agent, PlaybookAgent):
            return ""
        return _playbook_path(env_dir, config, spec.agent).read_text(encoding="utf-8")

    tools_by_path: dict[Path, list[dict]] = {}

    def tools(spec: EpisodeSpec) -> list[dict]:
        if not isinstance(spec.agent, PlaybookAgent):
            return []
        path = _playbook_path(env_dir, config, spec.agent)
        if path not in tools_by_path:
            tools_by_path[path] = playbook_tools(path)
        return tools_by_path[path]

    def make_adaptive(spec: EpisodeSpec) -> AdaptiveLLMUser:
        return AdaptiveLLMUser(
            spec.user, user_llm, clock=spec.clock, opts=config.user_opts
        )

    return RunContext(
        make_agent=make_agent,
        make_user=default_user(make_adaptive),
        env_dir=env_dir,
        judge=judge,
        handlers=load_handlers(config.handlers),
        agent_instructions=instructions,
        agent_tools=tools,
        thresholds=config.thresholds,
        concurrency=config.concurrency,
    )


def _playbook_path(env_dir: Path, config: EnvConfig, agent: PlaybookAgent) -> Path:
    playbook_id = agent.ref.partition("@")[0]
    if playbook_id not in config.playbooks:
        raise ConfigError(f"playbook {playbook_id!r} is not listed in env.yaml")
    return env_dir / config.playbooks[playbook_id]


def cmd_env_run(args: argparse.Namespace) -> int:
    """Run an environment directory and print its report."""
    load_dotenv()
    env_dir = Path(args.env)
    out = Path(args.out or DEFAULT_OUT)
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    try:
        config, specs = load_env(env_dir)
        ctx = build_context(env_dir, config, specs)
        check_specs(specs, ctx)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    async def _run() -> dict:
        return await run(specs, ctx, out, run_id)

    summary = anyio.run(_run)
    print(format_report(summary))
    print(f"\nwrote {out / run_id}")
    return 0


def cmd_env_report(args: argparse.Namespace) -> int:
    """Print a finished run's report."""
    try:
        summary = load_summary(Path(args.out or DEFAULT_OUT), args.run_id)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(format_report(summary))
    return 0


def cmd_import_corpus(args: argparse.Namespace) -> int:
    """Write a corpus's personas as ``voiceenv/v1`` scenario files."""
    import yaml

    from superdialog.playbook.eval.models import CorpusSpec

    corpus = CorpusSpec.model_validate(
        yaml.safe_load(Path(args.corpus).read_text(encoding="utf-8"))
    )
    specs = specs_from_corpus(
        corpus,
        playbook_ref=args.playbook_ref,
        clock=args.clock,
        language=args.language,
        trials=args.trials,
    )
    out = Path(args.out)
    targets = [out / f"{s.id}.yaml" for s in specs]
    existing = [str(t) for t in targets if t.exists()]
    if existing:
        print(f"refusing to overwrite {existing}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    for spec, target in zip(specs, targets, strict=True):
        data = spec.model_dump(mode="json", by_alias=True, exclude_defaults=True)
        target.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    skipped = len(corpus.edge_scenarios)
    print(f"wrote {len(specs)} specs to {out} ({skipped} edge scenarios skipped)")
    return 0
