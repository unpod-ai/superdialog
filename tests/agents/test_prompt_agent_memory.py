"""A memory plugged into :class:`superdialog.PromptAgent`."""

from __future__ import annotations

import asyncio
import inspect
import json
from contextlib import aclosing
from typing import Any

import pytest

from superdialog import MemoryQuery, MemoryResult, PromptAgent
from superdialog.memory.protocol import passages_block

from .test_prompt_agent import (
    LOOKUP_SCHEMA,
    SYSTEM,
    FakeProvider,
    _cancel_while,
    agent_with,
    collect,
    make_tool,
    tool_call,
)

HANG = object()
FOUND = MemoryResult("A visit costs Rs 499.")
FOUND_BLOCK = {"role": "system", "content": passages_block(FOUND)}
UNFINISHED_BLOCK = {
    "role": "system",
    "content": passages_block(MemoryResult("", complete=False)),
}


class FakeMemory:
    """Records its calls. Each lookup takes the next answer, then ``FOUND``.

    An exception is raised, and ``HANG`` sets ``hanging`` and never returns.
    """

    def __init__(self, *answers: Any) -> None:
        self._answers = list(answers)
        self.queries: list[MemoryQuery] = []
        self.remembered: list[tuple[str, str]] = []
        self.hanging = asyncio.Event()

    async def recall(self, query: MemoryQuery) -> MemoryResult | None:
        self.queries.append(query)
        answer = self._answers.pop(0) if self._answers else FOUND
        if answer is HANG:
            self.hanging.set()
            await asyncio.Event().wait()
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def remember(self, user_text: str, agent_reply: str) -> None:
        self.remembered.append((user_text, agent_reply))


def system(content: str) -> dict[str, Any]:
    return {"role": "system", "content": content}


def user(content: str) -> dict[str, Any]:
    return {"role": "user", "content": content}


def said(content: str) -> dict[str, Any]:
    return {"role": "assistant", "content": content}


# ---- without memory nothing changes -------------------------------------------


async def test_without_memory_requests_are_unchanged() -> None:
    provider = FakeProvider([["Hello!"], ["Rs 499."], ["Anything else?"]])
    agent = agent_with(provider, system_extras=lambda: [system("today")])

    await collect(agent.greet())
    await collect(agent.stream("price?", directive="Reply in Hindi."))
    await collect(agent.recover())

    head = [system(SYSTEM), system("today")]
    assert [r["messages"] for r in provider.requests] == [
        [*head, user(PromptAgent.OPENING_CUE)],
        [*head, said("Hello!"), system("Reply in Hindi."), user("price?")],
        [
            *head,
            said("Hello!"),
            user("price?"),
            said("Rs 499."),
            user(PromptAgent.RECOVERY_CUE),
        ],
    ]


async def test_without_memory_the_request_is_built_before_the_turn_counts() -> None:
    seen: list[int] = []

    def extras() -> list[dict[str, Any]]:
        seen.append(agent.turn_no)
        if len(seen) == 2:
            raise ValueError("no date")
        return []

    agent = agent_with(FakeProvider(), system_extras=extras)

    await agent.turn("one")
    with pytest.raises(ValueError, match="no date"):
        await agent.turn("two")

    assert seen == [0, 1]
    assert agent.turn_no == 1
    assert agent.messages == [user("one"), said("ok")]


# ---- one lookup per caller turn -----------------------------------------------


async def test_passages_come_after_history_and_before_the_directive() -> None:
    provider = FakeProvider([["Hello!"], ["It is Rs 499."]])
    agent = agent_with(provider, memory=FakeMemory(None, FOUND))
    await agent.turn("hi")
    expected = agent.request_messages(
        "price?", directive="Reply in Hindi.", passages=passages_block(FOUND)
    )

    await collect(agent.stream("price?", directive="Reply in Hindi."))

    assert provider.messages() == expected
    assert expected == [
        system(SYSTEM),
        user("hi"),
        said("Hello!"),
        FOUND_BLOCK,
        system("Reply in Hindi."),
        user("price?"),
    ]


async def test_one_lookup_however_many_tool_rounds() -> None:
    memory = FakeMemory()
    provider = FakeProvider([[tool_call("lookup")], [tool_call("lookup")], ["Done."]])
    agent = agent_with(
        provider,
        python_tools={"lookup": make_tool()},
        tool_schemas={"lookup": LOOKUP_SCHEMA},
        memory=memory,
    )

    await agent.turn("price?")

    assert memory.queries == [MemoryQuery(kind="turn", text="price?")]
    assert len(provider.requests) == 3
    assert all(r["messages"][1] == FOUND_BLOCK for r in provider.requests)


async def test_passages_never_enter_history() -> None:
    provider = FakeProvider([["Hello!"], ["It is Rs 499."], ["Yes."]])
    agent = agent_with(provider, memory=FakeMemory(FOUND, FOUND, None))

    await collect(agent.greet())
    await agent.turn("price?")
    await agent.turn("thanks")

    assert agent.messages == [
        said("Hello!"),
        user("price?"),
        said("It is Rs 499."),
        user("thanks"),
        said("Yes."),
    ]
    assert FOUND.text not in json.dumps([m.content for m in agent.chat_ctx.items])
    assert provider.messages() == [system(SYSTEM), *agent.messages[:-1]]


async def test_the_query_carries_the_previous_turn_and_reply() -> None:
    memory = FakeMemory()
    provider = FakeProvider(
        [["Let me check.", tool_call("lookup")], ["Monday to Friday."]]
    )
    agent = agent_with(
        provider,
        python_tools={"lookup": make_tool()},
        tool_schemas={"lookup": LOOKUP_SCHEMA},
        memory=memory,
    )

    await agent.turn("which days?")
    await agent.turn("and Sunday?")

    assert memory.queries[1] == MemoryQuery(
        kind="turn",
        text="and Sunday?",
        previous="which days?",
        agent_reply="Let me check. Monday to Friday.",
    )
    assert memory.remembered[0] == ("which days?", "Let me check. Monday to Friday.")


async def test_the_query_reads_the_text_parts_of_a_message() -> None:
    memory = FakeMemory()
    agent = agent_with(FakeProvider(), memory=memory)
    image = {"type": "image_url", "image_url": {"url": "data:,"}}
    parts = [
        {"type": "text", "text": "which"},
        image,
        {"type": "text", "text": "days?"},
    ]
    agent.messages.append({"role": "user", "content": parts})

    await agent.turn("this week")

    assert memory.queries == [MemoryQuery(kind="turn", text="which days? this week")]


# ---- a memory that fails does not break the turn --------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        ValueError("down"),
        asyncio.CancelledError(),
        BaseException("a panic in a library written in Rust"),
        MemoryResult(json.loads("null")),
    ],
)
async def test_a_failed_lookup_still_gets_a_reply(answer: Any) -> None:
    provider = FakeProvider([["Let me check that."]])
    agent = agent_with(provider, memory=FakeMemory(answer))

    result = await agent.turn("price?")

    assert getattr(result, "text", None) == "Let me check that."
    assert provider.messages() == [system(SYSTEM), UNFINISHED_BLOCK, user("price?")]


async def test_a_lookup_that_hangs_waits_no_longer_than_the_limit() -> None:
    provider = FakeProvider([["Let me check that."]])
    agent = agent_with(provider, memory=FakeMemory(HANG), memory_timeout=0.01)

    async with asyncio.timeout(0.3):  # less than the default limit
        await agent.turn("price?")

    default = inspect.signature(PromptAgent).parameters["memory_timeout"].default
    assert default == 0.5
    assert provider.messages() == [system(SYSTEM), UNFINISHED_BLOCK, user("price?")]
    assert agent.messages == [user("price?"), said("Let me check that.")]


# ---- interruptions --------------------------------------------------------------


async def test_a_barge_in_during_the_lookup_keeps_the_callers_words() -> None:
    memory = FakeMemory(None, HANG)
    provider = FakeProvider([[tool_call("lookup")], ["Hello!"], ["Sure."]])
    agent = agent_with(
        provider,
        python_tools={"lookup": make_tool()},
        tool_schemas={"lookup": LOOKUP_SCHEMA},
        memory=memory,
    )
    await agent.turn("hi")  # leaves a tool round that must not be recorded again
    before = list(agent.messages)

    await _cancel_while(agent, memory.hanging, "I want")

    assert agent.messages == [*before, user("I want"), said("")]
    assert len(provider.requests) == 2
    assert agent.turn_no == 2
    assert memory.remembered == [("hi", "Hello!"), ("I want", "")]

    # The caller goes on with no reply between: one question, in two parts.
    await agent.turn("a refund")

    assert memory.queries[-1].text == "I want a refund"
    assert memory.remembered[2:] == [("a refund", "Sure.")]


async def test_closing_the_turn_during_the_lookup_records_it_once() -> None:
    memory = FakeMemory(HANG)
    agent = agent_with(FakeProvider(), memory=memory)
    turn = agent.stream("price?")
    step = turn.__anext__()
    step.send(None)  # runs up to the wait for the lookup

    step.close()  # GeneratorExit at an await: nothing may be awaited after it
    await turn.aclose()

    assert agent.messages == [user("price?"), said("")]
    assert memory.remembered == [("price?", "")]


async def test_remember_receives_only_what_was_spoken() -> None:
    memory = FakeMemory()
    provider = FakeProvider([["I can help", " with that."], ["Rs 499."]])
    agent = agent_with(provider, memory=memory)

    async with aclosing(agent.stream("hi")) as gen:
        async for _ in gen:
            break
    await agent.turn("price?")

    assert memory.remembered == [("hi", "I can help"), ("price?", "Rs 499.")]


# ---- replies with no caller turn --------------------------------------------------


async def test_the_greeting_is_looked_up_by_kind() -> None:
    memory = FakeMemory()
    provider = FakeProvider([["Welcome back!"]])
    agent = agent_with(provider, memory=memory)
    agent.assist("The caller has visited before.")

    await collect(agent.greet())

    assert memory.queries == [MemoryQuery(kind="greeting")]
    assert provider.messages() == [
        system(SYSTEM),
        system("The caller has visited before."),
        FOUND_BLOCK,
        user(PromptAgent.OPENING_CUE),
    ]
    assert memory.remembered == []


async def test_recover_reuses_the_last_passages_without_a_lookup() -> None:
    memory = FakeMemory()
    provider = FakeProvider([["It is Rs 4,999."], ["It is Rs 499."]])
    agent = agent_with(provider, memory=memory)
    await agent.turn("price?")
    agent.correct_last_reply("It is", "The caller heard only: It is.")

    await collect(agent.recover())

    assert len(memory.queries) == 1
    # "The system note above" in the cue is the host's note, not the passages.
    assert provider.messages() == [
        system(SYSTEM),
        FOUND_BLOCK,
        user("price?"),
        said("It is"),
        system("The caller heard only: It is."),
        user(PromptAgent.RECOVERY_CUE),
    ]
    assert len(memory.remembered) == 1


async def test_recover_after_a_greeting_keeps_the_note_next_to_the_cue() -> None:
    provider = FakeProvider([["Hello and welcome!"], ["How can I help?"]])
    agent = agent_with(provider, memory=FakeMemory())
    await collect(agent.greet())
    agent.correct_last_reply("Hello", "The caller heard only: Hello.")

    await collect(agent.recover())

    assert provider.messages() == [
        system(SYSTEM),
        FOUND_BLOCK,
        said("Hello"),
        system("The caller heard only: Hello."),
        user(PromptAgent.RECOVERY_CUE),
    ]


async def test_recover_never_uses_an_older_turns_passages() -> None:
    provider = FakeProvider()
    memory = FakeMemory(FOUND, None, FOUND, HANG)
    agent = agent_with(provider, memory=memory)

    await agent.turn("price?")
    await agent.turn("thanks")  # the memory chose not to search
    await collect(agent.recover())
    assert FOUND_BLOCK not in provider.messages()

    await agent.turn("price?")
    await _cancel_while(agent, memory.hanging, "and Sunday?")
    await collect(agent.recover())
    assert FOUND_BLOCK not in provider.messages()
    # The question still has no answer, so the model must not guess one.
    assert UNFINISHED_BLOCK in provider.messages()
