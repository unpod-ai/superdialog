"""The episode loop: how a conversation ends, and what gets logged."""

import asyncio
from pathlib import Path

from superdialog.voiceenv.episode import run_episode
from superdialog.voiceenv.events import EpisodeLog
from superdialog.voiceenv.sim import UserTurn
from superdialog.voiceenv.sim.scripted import ScriptedUser
from superdialog.voiceenv.spec import Budgets
from superdialog.voiceenv.transports import InfraError
from superdialog.voiceenv.transports.text import TextTransport
from tests.voiceenv.fakes import FakeEndpoint

BUDGETS = Budgets(max_turns=5, max_duration_s=5)


class Moves:
    """A caller that plays fixed moves, then speaks 'more' forever."""

    def __init__(self, *moves: UserTurn) -> None:
        self._moves = list(moves)

    async def next_turn(self, conversation: list[dict[str, str]]) -> UserTurn:
        return self._moves.pop(0) if self._moves else UserTurn("more")


def _run(tmp_path: Path, endpoint: FakeEndpoint, user, budgets=BUDGETS):  # type: ignore[no-untyped-def]
    log = EpisodeLog("ep", tmp_path / "events.jsonl")
    outcome = asyncio.run(run_episode(TextTransport(endpoint, log), user, log, budgets))
    return outcome, log


def test_user_hangs_up_after_goodbye(tmp_path: Path) -> None:
    endpoint = FakeEndpoint()
    user = Moves(UserTurn("friday"), UserTurn("bye", action="end_call"))
    outcome, log = _run(tmp_path, endpoint, user)
    assert outcome.end_reason == "user_ended"
    assert endpoint.sent == ["friday", "bye"]  # goodbye is still delivered
    assert outcome.turns == 2
    assert [m["role"] for m in outcome.conversation] == ["agent"] + [
        "user",
        "agent",
    ] * 2
    assert [e.kind for e in log.events[-2:]] == ["end_call", "episode_end"]
    assert log.events[-1].payload == {"end_reason": "user_ended", "turns": 2}


def test_silent_hang_up_sends_nothing(tmp_path: Path) -> None:
    endpoint = FakeEndpoint()
    outcome, _ = _run(tmp_path, endpoint, Moves(UserTurn("", action="end_call")))
    assert outcome.end_reason == "user_ended"
    assert endpoint.sent == []


def test_agent_ends_the_call(tmp_path: Path) -> None:
    outcome, _ = _run(tmp_path, FakeEndpoint(end_after=2), Moves())
    assert outcome.end_reason == "agent_ended"
    assert outcome.turns == 2


def test_turn_budget(tmp_path: Path) -> None:
    endpoint = FakeEndpoint()
    outcome, _ = _run(tmp_path, endpoint, Moves())
    assert outcome.end_reason == "max_turns"
    assert len(endpoint.sent) == BUDGETS.max_turns


def test_two_silent_turns_end_as_inactivity(tmp_path: Path) -> None:
    user = Moves(UserTurn("", action="keep_listening"), UserTurn("   "))
    outcome, log = _run(tmp_path, FakeEndpoint(), user)
    assert outcome.end_reason == "inactivity"
    assert [e.kind for e in log.events].count("keep_listening") == 2


def test_speaking_resets_silence(tmp_path: Path) -> None:
    listen = UserTurn("", action="keep_listening")
    user = Moves(listen, UserTurn("hi"), listen, UserTurn("bye", action="end_call"))
    outcome, _ = _run(tmp_path, FakeEndpoint(), user)
    assert outcome.end_reason == "user_ended"


def test_duration_budget(tmp_path: Path) -> None:
    class Slow(FakeEndpoint):
        async def turn(self, text: str) -> str:
            await asyncio.sleep(1)
            return "late"

    budgets = Budgets(max_turns=5, max_duration_s=0.05)
    outcome, log = _run(tmp_path, Slow(), Moves(), budgets)
    assert outcome.end_reason == "timeout"
    assert log.events[-1].kind == "episode_end"


def test_infra_error_is_reported_not_raised(tmp_path: Path) -> None:
    class Down(FakeEndpoint):
        async def start(self) -> str:
            raise InfraError("refused")

    outcome, _ = _run(tmp_path, Down(), ScriptedUser(["hi"]))
    assert outcome.end_reason == "infra_error"
    assert outcome.error == "refused"


def test_scripted_episode_ends_when_script_runs_out(tmp_path: Path) -> None:
    endpoint = FakeEndpoint()
    outcome, _ = _run(tmp_path, endpoint, ScriptedUser(["a", "b"]))
    assert endpoint.sent == ["a", "b"]
    assert outcome.end_reason == "user_ended"


def test_crashing_agent_is_an_agent_error(tmp_path: Path) -> None:
    class Crash(FakeEndpoint):
        async def turn(self, text: str) -> str:
            raise KeyError("slot")

    outcome, log = _run(tmp_path, Crash(), ScriptedUser(["hi"]))
    assert outcome.end_reason == "agent_error"
    assert outcome.error == "KeyError: 'slot'"
    assert log.events[-1].payload["end_reason"] == "agent_error"


def test_failing_user_llm_is_infra_not_agent(tmp_path: Path) -> None:
    class BrokenUser:
        async def next_turn(self, conversation: list[dict[str, str]]) -> UserTurn:
            raise RuntimeError("user llm down")

    outcome, _ = _run(tmp_path, FakeEndpoint(), BrokenUser())
    assert outcome.end_reason == "infra_error"
    assert "user simulator failed" in (outcome.error or "")
