"""The runner end to end: scenarios x trials, validation, scoring, output."""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from superdialog.eval.voiceenv_cli import build_context, cmd_env_report, cmd_env_run
from superdialog.voiceenv.env import load_env, load_handlers
from superdialog.voiceenv.judges import ConfigError
from superdialog.voiceenv.runner import (
    RunContext,
    check_specs,
    default_user,
    format_report,
    load_summary,
    run,
)
from superdialog.voiceenv.sim.scripted import ScriptedUser
from superdialog.voiceenv.spec import EpisodeSpec
from superdialog.voiceenv.transports import InfraError
from superdialog.voiceenv.world import World
from tests.voiceenv.fakes import (
    SPEC,
    FakeEndpoint,
    FakeJudge,
    good_judge,
    spec,
    write_env,
)


def book(params: dict[str, Any], db: dict[str, Any], call_index: int) -> dict:
    """Sandbox handler: store the booking."""
    db["bookings"]["b1"] = {"day": params["day"]}
    return {"ref": "B1"}


HANDLERS = {("POST", "/book"): book}
SCRIPT = ["Friday please", "Yes, book it"]


class Clinic(FakeEndpoint):
    """A good agent: books through the world, then confirms."""

    def __init__(self, world: World | None) -> None:
        super().__init__(self._answer)
        self.world = world

    def _answer(self, text: str) -> str:
        return "Friday at 10 is free. Shall I book it?"

    async def turn(self, text: str) -> str:
        self.sent.append(text)
        if "book it" not in text:
            return self._answer(text)
        if self.world is None:  # grade C: nothing to book against
            return "Done."
        status, _ = await self.world.http(
            method="POST",
            url="http://x/book",
            headers={},
            body={"day": "friday"},
            timeout=1,
        )
        self._events += [
            ("agent", "tool_call", {"tool": "book", "args": {"day": "friday"}}),
            ("tool", "tool_result", {"tool": "book", "ok": status == 200}),
        ]
        return "Your appointment is confirmed, reference B1."


class Liar(FakeEndpoint):
    """A broken agent: claims the booking without calling the tool."""

    def __init__(self, world: World | None) -> None:
        super().__init__(lambda _t: "You're all booked for Friday!")


def _ctx(tmp_path: Path, agent: type = Clinic, **kw: Any) -> RunContext:
    return RunContext(
        make_agent=lambda s, w: agent(w),
        make_user=default_user(lambda s: ScriptedUser(SCRIPT)),
        env_dir=_env(tmp_path),
        handlers=HANDLERS,
        **kw,
    )


def _env(tmp_path: Path) -> Path:
    root = tmp_path / "env"
    if not root.exists():
        write_env(root, [{**SPEC, "user": {**SPEC["user"], "script": SCRIPT}}])
    return root


def _run(specs: list[EpisodeSpec], ctx: RunContext, out: Path, run_id: str = "r1"):  # type: ignore[no-untyped-def]
    return asyncio.run(run(specs, ctx, out, run_id))


def _scripted(**overrides: Any) -> EpisodeSpec:
    return spec(user={**SPEC["user"], "script": SCRIPT}, **overrides)


def test_good_agent_passes_every_trial(tmp_path: Path) -> None:
    out = tmp_path / "runs"
    summary = _run([_scripted()], _ctx(tmp_path, judge=FakeJudge(good_judge)), out)
    scenario = summary["scenarios"]["clinic.book"]
    assert (scenario["n"], scenario["c"]) == (3, 3)
    assert summary["pass_power_k"] == 1.0
    assert summary["statuses"] == {"scored": 3}
    assert summary["oracle_violations"] == 0
    assert scenario["mean_reward"] == pytest.approx(1.0, abs=0.05)

    trial = out / "r1" / "records" / "clinic.book" / "trial_0"
    result = json.loads((trial / "result.json").read_text())
    assert result["status"] == "scored"
    assert result["metrics"]["task_completion"]["score"] == 1.0
    assert result["decision"]["accuracy"] is True
    kinds = [json.loads(line)["kind"] for line in (trial / "events.jsonl").open()]
    assert kinds[0] == "connected"
    assert "tool_result" in kinds and "episode_end" in kinds
    assert kinds.count("validation") == 1  # valid_end; scripted: no fidelity judge
    assert kinds[-1] == "metric"
    config = json.loads((out / "r1" / "config.json").read_text())
    assert set(config["specs"]) == {"clinic.book"}
    assert json.loads((out / "r1" / "summary.json").read_text()) == summary


def test_scripted_user_skips_behavioural_judge(tmp_path: Path) -> None:
    judge = FakeJudge(good_judge)
    _run([_scripted(trials=1)], _ctx(tmp_path, judge=judge), tmp_path / "runs")
    assert not any("determining whether a simulated user" in p for p in judge.prompts)


def test_broken_playbook_fails_the_same_scenarios_every_run(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, agent=Liar)
    runs = [
        _run([_scripted()], ctx, tmp_path / "runs", run_id=f"r{i}") for i in range(2)
    ]
    for summary in runs:
        scenario = summary["scenarios"]["clinic.book"]
        assert scenario["c"] == 0 and summary["pass_power_k"] == 0.0
        assert scenario["oracle_violations"] == ["claims_booking_without_receipt"]
        assert scenario["mean_reward"] == -1.0
    trial = tmp_path / "runs" / "r0" / "records" / "clinic.book" / "trial_0"
    result = json.loads((trial / "result.json").read_text())
    assert result["metrics"]["task_completion"]["score"] == 0.0
    assert result["metrics"]["task_completion"]["details"]["diff"]
    assert result["metrics"]["faithfulness"]["score"] == 0.0
    assert result["reward"] == {
        "vector": result["reward"]["vector"],
        "scalar": -1.0,
        "trainable": False,
        "hard_violations": ["claims_booking_without_receipt"],
    }


def test_invalid_simulation_after_two_reruns(tmp_path: Path) -> None:
    looping = spec(user={**SPEC["user"], "script": ["hi"] * 20}, trials=1)
    out = tmp_path / "runs"
    summary = _run([looping], _ctx(tmp_path), out)
    assert summary["statuses"] == {"invalid_simulation": 1}
    assert summary["scenarios"]["clinic.book"]["pass_power_k"] is None
    record = out / "r1" / "records" / "clinic.book"
    assert sorted(p.name for p in record.iterdir()) == [
        "trial_0",
        "trial_0_failed_attempt_0",
        "trial_0_failed_attempt_1",
    ]
    result = json.loads((record / "trial_0" / "result.json").read_text())
    assert result["attempts"] == 3 and result["reward"] is None


def test_infra_error_is_reported_and_not_retried(tmp_path: Path) -> None:
    class Down(FakeEndpoint):
        def __init__(self, world: World | None) -> None:
            super().__init__()

        async def start(self) -> str:
            raise InfraError("refused")

    summary = _run([_scripted(trials=1)], _ctx(tmp_path, agent=Down), tmp_path / "r")
    assert summary["statuses"] == {"infra_error": 1}
    result = json.loads(
        (
            tmp_path
            / "r"
            / "r1"
            / "records"
            / "clinic.book"
            / "trial_0"
            / "result.json"
        ).read_text()
    )
    assert result["attempts"] == 1 and result["error"] == "refused"


def test_concurrency_is_capped(tmp_path: Path) -> None:
    active, peak = 0, 0

    class Tracked(Clinic):
        async def start(self) -> str:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return "hi"

    specs = [_scripted(id=f"s{i}") for i in range(4)]
    _run(specs, _ctx(tmp_path, agent=Tracked, concurrency=2), tmp_path / "runs")
    assert peak == 2


def test_run_id_is_never_overwritten(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    _run([_scripted(trials=1)], ctx, tmp_path / "runs")
    with pytest.raises(FileExistsError):
        _run([_scripted(trials=1)], ctx, tmp_path / "runs")


def test_grade_c_run_excludes_task(tmp_path: Path) -> None:
    unverified = _scripted(trials=1, world={"tools": "none"})
    summary = _run([unverified], _ctx(tmp_path), tmp_path / "runs")
    assert summary["metrics"]["task_completion"] is None
    assert summary["scenarios"]["clinic.book"]["c"] == 1


def test_sidecar_grade_uses_the_verifier(tmp_path: Path) -> None:
    class Backend:
        async def fetch_state(self) -> dict:
            return {"bookings": {"b1": {"day": "friday"}}}

    sidecar = _scripted(
        trials=1,
        world={
            "tools": "sidecar",
            "expected_final_state": SPEC["world"]["expected_final_state"],
        },
    )
    ctx = _ctx(tmp_path, agent=Liar, make_verifier=lambda s: Backend())
    summary = _run([sidecar], ctx, tmp_path / "runs")
    assert summary["metrics"]["task_completion"] == 1.0


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"transport": "sbc_mulaw"}, "not available yet"),
        ({"oracle": {"forbidden": ["nope"]}}, "unknown oracle"),
        (
            {"world": {"tools": "sidecar", "expected_final_state": {}}},
            "needs a verifier",
        ),
    ],
)
def test_unrunnable_specs_fail_before_any_episode(
    tmp_path: Path, overrides: dict, match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        check_specs([spec(**overrides)], _ctx(tmp_path))
    assert not (tmp_path / "runs").exists()


def test_report_formats_summary(tmp_path: Path) -> None:
    _run([_scripted()], _ctx(tmp_path, agent=Liar), tmp_path / "runs")
    report = format_report(load_summary(tmp_path / "runs", "r1"))
    assert "pass^k 0%" in report
    assert "claims_booking_without_receipt" in report
    with pytest.raises(FileNotFoundError):
        load_summary(tmp_path / "runs", "missing")


# --- Env directory ---------------------------------------------------------


def test_load_env(tmp_path: Path) -> None:
    root = write_env(
        tmp_path / "env", [SPEC, {**SPEC, "id": "two"}], judge_model="anthropic/c"
    )
    (root / "notes.yaml").write_text("not: a spec")  # outside scenarios/: ignored
    config, specs = load_env(root)
    assert config.judge_model == "anthropic/c" and config.concurrency == 20
    assert [s.id for s in specs] == ["clinic.book", "two"]


def test_env_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="env.yaml"):
        load_env(tmp_path)
    empty = write_env(tmp_path / "empty", [])
    with pytest.raises(ConfigError, match="no scenario"):
        load_env(empty)
    dupes = write_env(tmp_path / "dupes", [SPEC])
    (dupes / "scenarios" / "copy.yaml").write_text(
        (dupes / "scenarios" / "clinic.book.yaml").read_text()
    )
    with pytest.raises(ConfigError, match="duplicate"):
        load_env(dupes)


def test_load_handlers() -> None:
    assert load_handlers(None) == {}
    assert load_handlers("tests.voiceenv.test_runner:HANDLERS") == HANDLERS
    with pytest.raises(ConfigError, match="module:ATTR"):
        load_handlers("tests.voiceenv.test_runner")


# --- CLI wiring ------------------------------------------------------------


def _args(**kw: Any) -> argparse.Namespace:
    return argparse.Namespace(**{"out": None, "run_id": None, **kw})


def test_same_provider_judge_fails_at_start(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    root = write_env(
        tmp_path / "env",
        [SPEC],
        playbooks={"clinic": "pb.yaml"},
        judge_model="openai/gpt-5",
    )
    code = cmd_env_run(_args(env=str(root), out=str(tmp_path / "runs")))
    assert code == 2
    assert "same provider" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_stale_playbook_pin_fails_at_start(tmp_path: Path) -> None:
    root = write_env(tmp_path / "env", [SPEC], playbooks={"clinic": "pb.yaml"})
    (root / "pb.yaml").write_text("playbook: []\n")
    config, _ = load_env(root)
    pinned = [spec(agent={"kind": "playbook", "ref": "clinic@0000000000000000"})]
    with pytest.raises(ValueError, match="pinned"):
        build_context(root, config, pinned)
    with pytest.raises(ConfigError, match="not listed"):
        build_context(root, config, [spec(agent={"kind": "playbook", "ref": "other"})])


def test_pipe_agent_uses_bearer_from_env(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("SV_TOKEN", "tok")
    root = write_env(
        tmp_path / "env",
        [SPEC],
        endpoint={"base_url": "http://sv", "api_key_env": "SV_TOKEN"},
    )
    config, _ = load_env(root)
    pipe = spec(agent={"kind": "pipe", "id": "agent-1"})
    endpoint = build_context(root, config, [pipe]).make_agent(pipe, None)
    assert endpoint._headers == {"Authorization": "Bearer tok"}  # type: ignore[attr-defined]
    assert endpoint._model == "agent-1"  # type: ignore[attr-defined]


def test_pipe_agent_without_endpoint(tmp_path: Path) -> None:
    root = write_env(tmp_path / "env", [SPEC])
    config, _ = load_env(root)
    with pytest.raises(ConfigError, match="endpoint"):
        build_context(root, config, [spec(agent={"kind": "pipe", "id": "a"})])


def test_report_command(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    _run([_scripted(trials=1)], _ctx(tmp_path), tmp_path / "runs")
    assert cmd_env_report(_args(run_id="r1", out=str(tmp_path / "runs"))) == 0
    assert "clinic.book" in capsys.readouterr().out
    assert cmd_env_report(_args(run_id="nope", out=str(tmp_path / "runs"))) == 1


def test_eval_run_ab_mode_still_needs_its_flags() -> None:
    from superdialog.eval.cli import cmd_run

    with pytest.raises(SystemExit, match="--playbook"):
        cmd_run(_args(env=None, playbook=None, dataset="d.yaml", out="o"))


def test_crashing_agent_fails_its_trials_without_aborting(tmp_path: Path) -> None:
    class Crash(FakeEndpoint):
        def __init__(self, world: World | None) -> None:
            super().__init__()

        async def turn(self, text: str) -> str:
            raise RuntimeError("boom")

    specs = [_scripted(), _scripted(id="healthy")]
    agents = {"clinic.book": Crash, "healthy": Clinic}
    ctx = _ctx(tmp_path)
    ctx = RunContext(**{**vars(ctx), "make_agent": lambda s, w: agents[s.id](w)})
    summary = _run(specs, ctx, tmp_path / "runs")
    crashed = summary["scenarios"]["clinic.book"]
    assert crashed["statuses"] == {"agent_error": 3}
    assert (crashed["n"], crashed["c"], crashed["pass_power_k"]) == (3, 0, 0.0)
    assert summary["scenarios"]["healthy"]["pass_power_k"] == 1.0
    result = json.loads(
        (
            tmp_path
            / "runs"
            / "r1"
            / "records"
            / "clinic.book"
            / "trial_0"
            / "result.json"
        ).read_text()
    )
    assert result["attempts"] == 1 and "boom" in result["error"]


def test_declared_tools_reach_the_judges(tmp_path: Path) -> None:
    tools = [
        {"name": "lookup", "tool_type": "read"},
        {"name": "book_slot", "tool_type": "write"},
    ]
    judge = FakeJudge(good_judge)
    adaptive = spec(trials=1)  # no script: the fidelity judge runs too

    def make_user(_s: EpisodeSpec) -> ScriptedUser:
        return ScriptedUser(SCRIPT)

    ctx = RunContext(
        **{
            **vars(_ctx(tmp_path, judge=judge)),
            "make_user": make_user,
            "agent_tools": lambda s: tools,
        }
    )
    _run([adaptive], ctx, tmp_path / "runs")
    faith = next(p for p in judge.prompts if "remains faithful" in p)
    assert '"name": "lookup"' in faith and '"name": "book_slot"' in faith
    fidelity = next(
        p for p in judge.prompts if "determining whether a simulated user" in p
    )
    assert '"name": "book_slot"' in fidelity
    assert '"name": "lookup"' not in fidelity  # only write tools


def test_import_corpus_command(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    from superdialog.eval.voiceenv_cli import cmd_import_corpus
    from superdialog.voiceenv.spec import load_spec

    corpus = tmp_path / "corpus.json"
    corpus.write_text(
        json.dumps(
            {
                "persona_tests": [{"name": "Asha", "traits": "calm", "goal": "Book"}],
                "edge_scenarios": [
                    {"checkpoint_id": "a.b", "utterance": "x", "expected_advance": None}
                ],
            }
        )
    )
    out = tmp_path / "env" / "scenarios" / "corpus"
    args = argparse.Namespace(
        corpus=str(corpus),
        playbook_ref="clinic",
        out=str(out),
        clock="2026-12-07T10:30:00+05:30",
        language="Hinglish",
        trials=3,
    )
    assert cmd_import_corpus(args) == 0
    assert "1 edge scenarios skipped" in capsys.readouterr().out
    written = load_spec(out / "clinic.asha.yaml")
    assert written.user.persona.language == "Hinglish"
    assert cmd_import_corpus(args) == 1  # never overwrites
