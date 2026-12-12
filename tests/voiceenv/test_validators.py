"""Validators and the re-run policy that marks INVALID_SIMULATION."""

from pathlib import Path

import pytest

from superdialog.voiceenv.validators import (
    MAX_RERUNS,
    Verdict,
    conversation_valid_end,
    run_validated,
    user_behavioral_fidelity,
)
from tests.voiceenv.fakes import FakeJudge, events, spec


@pytest.mark.parametrize(
    ("reason", "valid"),
    [
        ("user_ended", True),
        ("agent_ended", True),
        ("max_turns", False),
        ("timeout", False),
        ("inactivity", False),
    ],
)
def test_conversation_valid_end(reason: str, valid: bool) -> None:
    verdict = conversation_valid_end(reason)  # type: ignore[arg-type]
    assert verdict.valid is valid
    assert verdict.details == {"end_reason": reason}


async def _fidelity(tmp_path: Path, answer, reason: str = "user_ended") -> Verdict:  # type: ignore[no-untyped-def]
    judge = FakeJudge(lambda _p: answer)
    evs = events(
        tmp_path,
        ("agent", "utterance", {"text": "Hi"}),
        ("user", "utterance", {"text": "Friday please"}),
    )
    verdict = await user_behavioral_fidelity(spec(), evs, reason, judge)  # type: ignore[arg-type]
    verdict.details["prompt"] = judge.prompts[0]
    return verdict


async def test_faithful_user(tmp_path: Path) -> None:
    verdict = await _fidelity(tmp_path, {"rating": 1, "corruption_analysis": {}})
    assert verdict.valid
    prompt = verdict.details["prompt"]
    assert "- Friday please" in prompt  # intended user turns
    assert "Book a cleaning on Friday" in prompt  # the sim's own instructions
    assert "the user calling the end_call tool." in prompt


async def test_corrupted_user(tmp_path: Path) -> None:
    verdict = await _fidelity(tmp_path, {"rating": 0, "corruption_analysis": {"x": 1}})
    assert not verdict.valid
    assert verdict.details["analysis"] == {"x": 1}


async def test_judge_error_is_invalid(tmp_path: Path) -> None:
    assert not (await _fidelity(tmp_path, RuntimeError("down"))).valid


async def test_end_reason_shapes_the_prompt(tmp_path: Path) -> None:
    verdict = await _fidelity(tmp_path, {"rating": 1}, reason="timeout")
    assert "system timeout" in verdict.details["prompt"]


async def _validated(results: list[bool], max_reruns: int = MAX_RERUNS):  # type: ignore[no-untyped-def]
    ran: list[int] = []

    async def attempt(number: int) -> int:
        ran.append(number)
        return number

    async def validate(number: int) -> list[Verdict]:
        return [Verdict("v", results[number], {})]

    return await run_validated(attempt, validate, max_reruns=max_reruns), ran


async def test_valid_first_time_runs_once() -> None:
    validated, ran = await _validated([True])
    assert ran == [0] and validated.attempts == 1
    assert not validated.invalid_simulation


async def test_rerun_until_valid() -> None:
    validated, ran = await _validated([False, True, True])
    assert ran == [0, 1] and validated.attempt == 1
    assert not validated.invalid_simulation


async def test_invalid_after_two_reruns() -> None:
    validated, ran = await _validated([False, False, False, True])
    assert ran == [0, 1, 2]
    assert validated.attempts == 3
    assert validated.invalid_simulation


async def test_no_verdicts_counts_as_valid() -> None:
    async def attempt(n: int) -> int:
        return n

    async def validate(n: int) -> list[Verdict]:
        return []

    validated = await run_validated(attempt, validate)
    assert validated.attempts == 1 and not validated.invalid_simulation
