"""Simulated callers: AdaptiveLLMUser (EVA prompt + tools) and ScriptedUser."""

from datetime import datetime

from superdialog.voiceenv.prompts import bullets, render
from superdialog.voiceenv.sim import UserTurn
from superdialog.voiceenv.sim.adaptive import USER_TOOLS, AdaptiveLLMUser, system_prompt
from superdialog.voiceenv.sim.scripted import ScriptedUser
from tests.voiceenv.fakes import FakeLLM, said, spec

CLOCK = datetime.fromisoformat("2026-12-07T10:30:00+05:30")


def _user(*results):  # type: ignore[no-untyped-def]
    llm = FakeLLM(*results)
    return AdaptiveLLMUser(spec().user, llm, clock=CLOCK), llm


# --- AdaptiveLLMUser -------------------------------------------------------


def test_system_prompt_carries_goal_tree_facts_and_opening() -> None:
    prompt = system_prompt(spec().user, CLOCK)
    assert "Book a cleaning on Friday" in prompt
    assert "- the slot is on Friday" in prompt
    assert "the agent gives a booking reference" in prompt
    assert "no Friday slot is offered" in prompt
    assert '"name": "Asha"' in prompt
    assert "Hi, I want a cleaning" in prompt
    assert "Speak in English" in prompt
    assert CLOCK.isoformat() in prompt
    assert "end_call" in prompt


def test_system_prompt_is_domain_neutral() -> None:
    prompt = system_prompt(spec().user, CLOCK).lower()
    assert "passenger" not in prompt
    assert "seat" not in prompt
    assert "skyway" not in prompt


def test_empty_criteria_render_as_none() -> None:
    assert bullets(()) == "- none"
    assert bullets(["a", "b"]) == "- a\n- b"


async def test_plain_text_is_a_spoken_turn() -> None:
    user, llm = _user(said("Do you have Friday?"))
    turn = await user.next_turn([{"role": "agent", "content": "Hi"}])
    assert turn == UserTurn("Do you have Friday?")
    assert llm.calls[0]["tools"] == USER_TOOLS


async def test_roles_are_inverted_for_the_user_llm() -> None:
    user, llm = _user(said("ok"))
    convo = [
        {"role": "agent", "content": "Hello"},
        {"role": "user", "content": "Hi"},
        {"role": "agent", "content": "How can I help?"},
    ]
    await user.next_turn(convo)
    messages = llm.calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert [m["role"] for m in messages[1:]] == ["user", "assistant", "user"]


async def test_end_call_tool_ends_with_goodbye() -> None:
    user, _ = _user(said("Thanks, bye!", "end_call"))
    assert await user.next_turn([]) == UserTurn("Thanks, bye!", action="end_call")


async def test_end_call_in_flat_tool_shape() -> None:
    llm = FakeLLM(said(""))
    llm._results = [said("")]
    llm._results[0].tool_calls.append({"name": "end_call"})
    user = AdaptiveLLMUser(spec().user, llm, clock=CLOCK)
    assert (await user.next_turn([])).action == "end_call"


async def test_keep_listening_without_text() -> None:
    user, _ = _user(said("", "keep_listening"))
    assert await user.next_turn([]) == UserTurn("", action="keep_listening")


async def test_keep_listening_with_text_still_speaks() -> None:
    user, _ = _user(said("Sure, go on", "keep_listening"))
    assert (await user.next_turn([])).action == "speak"


async def test_opts_pass_through() -> None:
    llm = FakeLLM(said("hi"))
    user = AdaptiveLLMUser(spec().user, llm, clock=CLOCK, opts={"temperature": 0})
    await user.next_turn([])
    assert llm.calls[0]["opts"] == {"temperature": 0}


# --- ScriptedUser ----------------------------------------------------------


async def test_scripted_user_replays_then_hangs_up() -> None:
    user = ScriptedUser(["hi", "friday please"])
    assert await user.next_turn([]) == UserTurn("hi")
    assert await user.next_turn([{"role": "agent", "content": "x"}]) == UserTurn(
        "friday please"
    )
    assert (await user.next_turn([])).action == "end_call"


async def test_scripted_replay_is_deterministic() -> None:
    async def sent(user: ScriptedUser, replies: list[str]) -> list[str]:
        out = []
        for reply in replies:
            turn = await user.next_turn([{"role": "agent", "content": reply}])
            out.append(turn.text)
        return out

    turns = ["hi", "friday", "yes"]
    first = await sent(ScriptedUser(turns), ["a", "b", "c"])
    second = await sent(ScriptedUser(turns), ["totally", "different", "agent"])
    assert first == second == turns


async def test_empty_script_hangs_up_immediately() -> None:
    assert (await ScriptedUser([]).next_turn([])).action == "end_call"


def test_from_traversal_dedupes_quiescence_steps() -> None:
    traversal = {
        "traversal": [
            {"turn": 1, "user_message": "hi"},
            {"turn": 1, "user_message": "hi"},  # same turn, advance chain
            {"turn": 2, "user_message": None},
            {"turn": 3, "user_message": "friday"},
            {"user_message": "no turn id"},
        ]
    }
    assert ScriptedUser.from_traversal(traversal).turns == (
        "hi",
        "friday",
        "no turn id",
    )


def test_from_traversal_empty() -> None:
    assert ScriptedUser.from_traversal({}).turns == ()


def test_render_rejects_unknown_key() -> None:
    import pytest

    with pytest.raises(KeyError):
        render("judge.nope")
