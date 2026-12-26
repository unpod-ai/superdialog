"""Contract tests for :class:`superdialog.PromptAgent`.

One test per scenario in supervoice's OpenSpec change
``move-prompt-engine-to-superdialog`` (``specs/superdialog-prompt-agent``),
plus edge cases. A scripted fake ``LLMProvider`` keeps them hermetic.
"""

from __future__ import annotations

import asyncio
import copy
import json
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

import pytest

from superdialog import ROUND_BREAK, Agent, PromptAgent, PromptHooks, TurnResult
from superdialog.agents.prompt_agent import RoundRecord, _merge_tool_deltas
from superdialog.llm.provider import CompletionResult, StreamChunk

SYSTEM = "You are Riya, a clinic receptionist."
LOOKUP_SCHEMA = {
    "type": "function",
    "name": "lookup",
    "description": "Look up a price.",
    "parameters": {"type": "object", "properties": {"item": {"type": "string"}}},
}


def tool_call(name: str, args: dict[str, Any] | None = None, *, index: int = 0):
    """A tool call as streamed: name first, then the arguments in two pieces."""
    raw = json.dumps(args or {})
    half = len(raw) // 2
    return [
        {"index": index, "id": f"id_{name}_{index}", "function": {"name": name}},
        {"index": index, "function": {"arguments": raw[:half]}},
        {"index": index, "function": {"arguments": raw[half:]}},
    ]


class FakeProvider:
    """Scripted provider. Each round is a list of text chunks and delta lists.

    A ``str`` item streams as text; a ``list`` item streams each element as a
    ``tool_call_delta``; a ``dict`` item with ``usage`` streams usage only. An
    exhausted script answers ``"ok"``.
    """

    model = "fake/model"

    def __init__(self, rounds: list[list[Any]] | None = None) -> None:
        self._rounds = list(rounds or [])
        self.requests: list[dict[str, Any]] = []

    async def complete(self, messages, tools=None, **opts) -> CompletionResult:
        raise AssertionError("PromptAgent must stream")

    async def stream(
        self, messages: list[dict[str, Any]], tools=None, **opts: Any
    ) -> AsyncIterator[StreamChunk]:
        self.requests.append(
            {"messages": copy.deepcopy(messages), "tools": tools, "opts": dict(opts)}
        )
        script = self._rounds.pop(0) if self._rounds else ["ok"]
        for item in script:
            if isinstance(item, str):
                yield StreamChunk(text=item, tool_call_delta=None, done=False)
            elif isinstance(item, dict):
                yield StreamChunk(text=None, tool_call_delta=None, done=False, **item)
            else:
                for delta in item:
                    yield StreamChunk(text=None, tool_call_delta=delta, done=False)
        yield StreamChunk(text=None, tool_call_delta=None, done=True)

    def messages(self, n: int = -1) -> list[dict[str, Any]]:
        return self.requests[n]["messages"]


def make_tool(result: Any = "ok", calls: list[dict[str, Any]] | None = None):
    async def fn(args: dict[str, Any], state: Any) -> Any:
        if calls is not None:
            calls.append(args)
        return result

    return fn


def agent_with(provider: FakeProvider, **kw: Any) -> PromptAgent:
    return PromptAgent(SYSTEM, provider, **kw)


async def collect(gen: AsyncIterator[str]) -> list[str]:
    return [c async for c in gen]


def roles(messages: list[dict[str, Any]]) -> list[str]:
    return [m["role"] for m in messages]


# ---- PromptAgent implements the Agent protocol -----------------------------


async def test_plain_prompt_with_no_tools() -> None:
    provider = FakeProvider([["Hello", " there."]])
    extras = [{"role": "system", "content": "Today is Monday."}]
    agent = agent_with(provider, system_extras=lambda: extras)

    result = await agent.turn("hello")

    assert isinstance(result, TurnResult)
    assert result.text == "Hello there."
    sent = provider.requests[0]
    assert sent["messages"] == [
        {"role": "system", "content": SYSTEM},
        {"role": "system", "content": "Today is Monday."},
        {"role": "user", "content": "hello"},
    ]
    assert sent["tools"] is None
    assert "tool_choice" not in sent["opts"]
    assert agent.messages[-1] == {"role": "assistant", "content": "Hello there."}
    assert [(m.role, m.content) for m in agent.chat_ctx.items] == [
        ("user", "hello"),
        ("assistant", "Hello there."),
    ]


async def test_satisfies_agent_protocol_and_streams_chunks() -> None:
    agent = agent_with(FakeProvider([["a", "b"]]))
    assert isinstance(agent, Agent)

    chunks = [c async for c in await agent.turn("hi", stream=True)]

    assert [c.text for c in chunks] == ["a", "b", ""]
    assert chunks[-1].done is True


def test_importable_without_host_extras() -> None:
    code = (
        "import sys\n"
        "for m in ('pipecat', 'livekit', 'livekit.agents'):\n"
        "    sys.modules[m] = None\n"
        "from superdialog import PromptAgent, ROUND_BREAK\n"
        "assert ROUND_BREAK == '' and ROUND_BREAK.round_break\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('pipecat', 'livekit', 'supervoice', 'unpod') "
        "and sys.modules[m] is not None]\n"
        "assert not bad, bad\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr


# ---- Only fully defined tools are offered ----------------------------------


async def test_schema_without_implementation_is_not_offered() -> None:
    provider = FakeProvider()
    agent = agent_with(
        provider,
        python_tools={"end_call": make_tool()},
        tool_schemas={
            "lookup": LOOKUP_SCHEMA,
            "end_call": {"name": "end_call", "parameters": {"type": "object"}},
        },
    )

    await agent.turn("hi")

    names = [t["function"]["name"] for t in provider.requests[0]["tools"]]
    assert names == ["end_call"]


async def test_implementation_without_schema_sends_no_tools_option() -> None:
    provider = FakeProvider()
    agent = agent_with(provider, python_tools={"lookup": make_tool()})

    await agent.turn("hi")

    assert provider.requests[0]["tools"] is None


async def test_nested_schema_passes_through_unchanged() -> None:
    nested = {"type": "function", "function": {"name": "lookup", "parameters": {}}}
    provider = FakeProvider()
    agent = agent_with(
        provider, python_tools={"lookup": make_tool()}, tool_schemas={"lookup": nested}
    )

    await agent.turn("hi")

    assert provider.requests[0]["tools"] == [nested]


# ---- Bounded tool rounds with a closing round ------------------------------


def lookup_agent(provider: FakeProvider, result: Any = "499", calls=None):
    return agent_with(
        provider,
        python_tools={"lookup": make_tool(result, calls)},
        tool_schemas={"lookup": LOOKUP_SCHEMA},
    )


async def test_tool_then_reply() -> None:
    calls: list[dict[str, Any]] = []
    provider = FakeProvider([[tool_call("lookup", {"item": "x"})], ["It is 499."]])
    agent = lookup_agent(provider, calls=calls)

    out = await collect(agent.stream("price?"))

    assert calls == [{"item": "x"}]
    assert out == ["It is 499."]
    round2 = provider.messages(1)
    request, result = round2[-2], round2[-1]
    assert request["role"] == "assistant"
    assert request["content"] is None
    assert request["tool_calls"][0]["id"] == "id_lookup_0"
    assert request["tool_calls"][0]["function"] == {
        "name": "lookup",
        "arguments": '{"item": "x"}',
    }
    assert result == {"role": "tool", "tool_call_id": "id_lookup_0", "content": "499"}


async def test_model_calls_tools_every_round() -> None:
    calls: list[dict[str, Any]] = []
    rounds = [[tool_call("lookup")] for _ in range(PromptAgent.MAX_TOOL_ROUNDS)]
    rounds.append(["Here is what I found."])
    provider = FakeProvider(rounds)
    agent = lookup_agent(provider, calls=calls)

    out = await collect(agent.stream("go"))

    assert len(calls) == PromptAgent.MAX_TOOL_ROUNDS
    assert len(provider.requests) == PromptAgent.MAX_TOOL_ROUNDS + 1
    closing = provider.requests[-1]
    assert closing["opts"]["tool_choice"] == "none"
    assert closing["tools"] == provider.requests[0]["tools"]
    assert all("tool_choice" not in r["opts"] for r in provider.requests[:-1])
    assert out == ["Here is what I found."]


async def test_provider_ignores_tool_choice() -> None:
    calls: list[dict[str, Any]] = []
    rounds = [[tool_call("lookup")] for _ in range(PromptAgent.MAX_TOOL_ROUNDS + 1)]
    provider = FakeProvider(rounds)
    agent = lookup_agent(provider, calls=calls)

    await collect(agent.stream("go"))

    assert len(calls) == PromptAgent.MAX_TOOL_ROUNDS
    assert len(provider.requests) == PromptAgent.MAX_TOOL_ROUNDS + 1


async def test_max_tool_rounds_is_overridable() -> None:
    class OneRound(PromptAgent):
        MAX_TOOL_ROUNDS = 1

    provider = FakeProvider([[tool_call("lookup")], ["done"]])
    agent = OneRound(
        SYSTEM,
        provider,
        python_tools={"lookup": make_tool()},
        tool_schemas={"lookup": LOOKUP_SCHEMA},
    )

    await collect(agent.stream("go"))

    assert provider.requests[1]["opts"]["tool_choice"] == "none"


async def test_parallel_tool_calls_in_one_round() -> None:
    deltas = tool_call("lookup", {"item": "a"}, index=0) + tool_call(
        "lookup", {"item": "b"}, index=1
    )
    calls: list[dict[str, Any]] = []
    provider = FakeProvider([[deltas], ["both"]])
    agent = lookup_agent(provider, calls=calls)

    await collect(agent.stream("go"))

    assert calls == [{"item": "a"}, {"item": "b"}]
    assert roles(provider.messages(1)[-3:]) == ["assistant", "tool", "tool"]


# ---- Tool execution never raises into the turn ------------------------------


async def test_tool_raises() -> None:
    async def down(args: dict[str, Any], state: Any) -> Any:
        raise RuntimeError("down")

    provider = FakeProvider([[tool_call("lookup")], ["Sorry, try later."]])
    agent = agent_with(
        provider, python_tools={"lookup": down}, tool_schemas={"lookup": LOOKUP_SCHEMA}
    )

    out = await collect(agent.stream("price?"))

    tool_msg = provider.messages(1)[-1]
    assert json.loads(tool_msg["content"]) == {"status": "error", "message": "down"}
    assert out == ["Sorry, try later."]


async def test_unknown_tool() -> None:
    provider = FakeProvider([[tool_call("teleport")], ["Cannot do that."]])
    agent = lookup_agent(provider)

    await collect(agent.stream("go"))

    content = json.loads(provider.messages(1)[-1]["content"])
    assert content == {"status": "error", "message": "unknown tool teleport"}


@pytest.mark.parametrize("raw", ["{not json", "[1, 2]", ""])
async def test_unparseable_arguments_run_with_empty_args(raw: str) -> None:
    calls: list[dict[str, Any]] = []
    deltas = [
        {"index": 0, "id": "c1", "function": {"name": "lookup", "arguments": raw}}
    ]
    provider = FakeProvider([[deltas], ["ok"]])
    agent = lookup_agent(provider, calls=calls)

    await collect(agent.stream("go"))

    assert calls == [{}]


async def test_non_string_tool_result_is_json_encoded() -> None:
    provider = FakeProvider([[tool_call("lookup")], ["ok"]])
    agent = lookup_agent(provider, result={"price": 499})

    await collect(agent.stream("go"))

    assert provider.messages(1)[-1]["content"] == '{"price": 499}'


# ---- Round break between a spoken round and its tools ------------------------


async def test_speak_before_a_slow_tool() -> None:
    events: list[Any] = []

    async def slow(args: dict[str, Any], state: Any) -> str:
        events.append("tool ran")
        return "found"

    provider = FakeProvider(
        [["One moment, ", "checking."] + [tool_call("lookup")], ["Found it."]]
    )
    agent = agent_with(
        provider, python_tools={"lookup": slow}, tool_schemas={"lookup": LOOKUP_SCHEMA}
    )

    async for chunk in agent.stream("price?"):
        events.append(chunk)

    assert events == ["One moment, ", "checking.", ROUND_BREAK, "tool ran", "Found it."]
    assert getattr(events[2], "round_break", False) is True
    joined = "".join(c for c in events if c != "tool ran")
    assert joined == "One moment, checking.Found it."


async def test_no_round_break_for_a_silent_tool_round() -> None:
    provider = FakeProvider([[tool_call("lookup")], ["Found it."]])
    agent = lookup_agent(provider)

    out = await collect(agent.stream("go"))

    assert not any(getattr(c, "round_break", False) for c in out)


# ---- Tool rounds stay in the model's history --------------------------------


async def test_later_turn_sees_an_earlier_tool_result() -> None:
    provider = FakeProvider([[tool_call("lookup")], ["It is 499."], ["Yes, 499."]])
    agent = lookup_agent(provider, result="price=499")

    await agent.turn("what is the price?")
    await agent.turn("say the price again")

    turn2 = provider.messages(2)
    assert roles(turn2) == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert turn2[2]["tool_calls"][0]["function"]["name"] == "lookup"
    assert turn2[3]["content"] == "price=499"
    assert turn2[4] == {"role": "assistant", "content": "It is 499."}
    assert [m.role for m in agent.chat_ctx.items] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


async def test_oversized_tool_result() -> None:
    big = "x" * 10000
    provider = FakeProvider([[tool_call("lookup")], ["done"], ["next"]])
    agent = lookup_agent(provider, result=big)

    await agent.turn("go")
    assert provider.messages(1)[-1]["content"] == big  # same turn: full result
    await agent.turn("again")

    kept = provider.messages(2)[3]["content"]
    assert kept == "x" * 4000 + "... [truncated, 6000 more chars]"


async def test_tool_result_at_limit_is_not_truncated() -> None:
    exact = "y" * PromptAgent.TOOL_HISTORY_CHARS
    provider = FakeProvider([[tool_call("lookup")], ["done"]])
    agent = lookup_agent(provider, result=exact)

    await agent.turn("go")

    assert agent.messages[2]["content"] == exact


async def test_tool_only_turn_records_no_empty_reply() -> None:
    # end_call style: the tool round is the assistant's turn; the closing
    # reply is empty and adds no empty assistant message.
    provider = FakeProvider([[tool_call("lookup")], [""]])
    agent = lookup_agent(provider)

    await agent.turn("bye")

    assert roles(agent.messages) == ["user", "assistant", "tool"]


# ---- An interrupted turn records only what was streamed ---------------------


async def test_barge_in_mid_reply() -> None:
    provider = FakeProvider([["I can help", " with that", " and much more."]])
    agent = agent_with(provider)

    async with aclosing(agent.stream("hi")) as gen:
        async for chunk in gen:
            assert chunk == "I can help"
            break

    assert agent.messages == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "I can help"},
    ]
    assert agent.chat_ctx.items[-1].content == "I can help"


async def test_barge_in_at_round_break_before_tools() -> None:
    async def never_reached(args: dict[str, Any], state: Any) -> str:
        raise AssertionError("tool must not run")

    provider = FakeProvider([["Let me check."] + [tool_call("lookup")]])
    agent = agent_with(
        provider,
        python_tools={"lookup": never_reached},
        tool_schemas={"lookup": LOOKUP_SCHEMA},
    )

    # Close at the ROUND_BREAK: the round asked for tools but none ran.
    async with aclosing(agent.stream("price?")) as gen:
        async for chunk in gen:
            if getattr(chunk, "round_break", False):
                break

    assert agent.messages == [
        {"role": "user", "content": "price?"},
        {"role": "assistant", "content": "Let me check."},
    ]
    assert not any(m["role"] == "system" for m in agent.messages)


async def _cancel_while(agent: PromptAgent, gate: asyncio.Event, text: str) -> None:
    """Consume ``agent.stream(text)`` in a task; cancel it once ``gate`` is set."""

    async def consume() -> None:
        async with aclosing(agent.stream(text)) as gen:
            async for _ in gen:
                pass

    task = asyncio.create_task(consume())
    async with asyncio.timeout(1):  # the turn may end without setting the gate
        await gate.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_barge_in_mid_tool_round() -> None:
    second_started = asyncio.Event()

    async def book_slot(args: dict[str, Any], state: Any) -> str:
        return "booked 10:30"

    async def notify(args: dict[str, Any], state: Any) -> str:
        second_started.set()
        await asyncio.sleep(10)
        return "sent"

    deltas = tool_call("book_slot", index=0) + tool_call("notify", index=1)
    provider = FakeProvider([[deltas], ["unused"], ["Okay."]])
    schemas = {"book_slot": {"name": "book_slot"}, "notify": {"name": "notify"}}
    agent = agent_with(
        provider,
        python_tools={"book_slot": book_slot, "notify": notify},
        tool_schemas=schemas,
    )

    await _cancel_while(agent, second_started, "book me in")

    assert not any(m.get("tool_calls") for m in agent.messages)
    assert not any(m["role"] == "tool" for m in agent.messages)

    # Booking ran, caller cut in: the next request carries a note for it.
    await agent.turn("hello?")
    sent = provider.messages(-1)
    notes = [m["content"] for m in sent if m["role"] == "system"][1:]
    assert len(notes) == 1
    assert '"book_slot" already ran' in notes[0]
    assert "booked 10:30" in notes[0]
    assert "do not run it again" in notes[0]
    assert not any(m.get("tool_calls") for m in sent)


async def test_interrupted_tool_note_is_capped() -> None:
    gate = asyncio.Event()

    async def first(args: dict[str, Any], state: Any) -> str:
        return "z" * 1000

    async def second(args: dict[str, Any], state: Any) -> str:
        gate.set()
        await asyncio.sleep(10)
        return ""

    deltas = tool_call("first", index=0) + tool_call("second", index=1)
    agent = agent_with(
        FakeProvider([[deltas]]),
        python_tools={"first": first, "second": second},
        tool_schemas={"first": {"name": "first"}, "second": {"name": "second"}},
    )

    await _cancel_while(agent, gate, "go")

    note = agent.messages[-1]["content"]
    assert "z" * 300 in note
    assert "z" * 301 not in note


async def test_finished_round_gets_no_duplicate_note() -> None:
    provider = FakeProvider([[tool_call("lookup")], ["The price is", " 499 rupees."]])
    agent = lookup_agent(provider)

    async with aclosing(agent.stream("price?")) as gen:
        async for chunk in gen:
            if chunk == "The price is":
                break

    assert roles(agent.messages) == ["user", "assistant", "tool", "assistant"]
    assert agent.messages[-1]["content"] == "The price is"
    assert not any(m["role"] == "system" for m in agent.messages)


# ---- Cued replies are not recorded as caller turns --------------------------


async def test_greeting_is_remembered_and_the_cue_is_not() -> None:
    provider = FakeProvider([["Hi, this is Riya"], ["How can I help?"]])
    agent = agent_with(provider)
    agent.assist("The caller's name is Asha.")

    greeting = "".join(await collect(agent.greet()))
    await agent.turn("hello")

    assert greeting == "Hi, this is Riya"
    greet_req = provider.messages(0)
    assert greet_req[1] == {"role": "system", "content": "The caller's name is Asha."}
    assert greet_req[-1]["content"] == PromptAgent.OPENING_CUE
    turn_req = provider.messages(1)
    assert {"role": "assistant", "content": "Hi, this is Riya"} in turn_req
    assert all(m["content"] != PromptAgent.OPENING_CUE for m in turn_req)
    assert agent.chat_ctx.items[0].content == "Hi, this is Riya"


async def test_greet_sends_only_system_context_from_history() -> None:
    provider = FakeProvider([["a"], ["b"], ["c"]])
    agent = agent_with(provider)
    await agent.turn("earlier")
    agent.assist("context")

    await collect(agent.greet())

    assert roles(provider.messages(-1)) == ["system", "system", "user"]


async def test_recover_includes_full_history_and_drops_the_cue() -> None:
    provider = FakeProvider([["Your total is 4,999"], ["Let me check the total."]])
    agent = agent_with(provider)
    await agent.turn("total?")
    agent.correct_last_reply("Let me get you the total.", note="The total was removed")

    out = await collect(agent.recover())

    sent = provider.messages(-1)
    assert sent[1:4] == [
        {"role": "user", "content": "total?"},
        {"role": "assistant", "content": "Let me get you the total."},
        {"role": "system", "content": "The total was removed"},
    ]
    assert sent[-1]["content"] == PromptAgent.RECOVERY_CUE
    assert out == ["Let me check the total."]
    assert agent.messages[-1] == {
        "role": "assistant",
        "content": "Let me check the total.",
    }
    assert all(m["content"] != PromptAgent.RECOVERY_CUE for m in agent.messages)
    assert agent.turn_no == 2


async def test_cued_reply_runs_tools() -> None:
    provider = FakeProvider([[tool_call("lookup")], ["Hi, your slot is booked."]])
    agent = lookup_agent(provider)

    await collect(agent.greet())

    assert roles(agent.messages) == ["assistant", "tool", "assistant"]


# ---- Correcting the last reply to what was heard ----------------------------


async def test_guard_cut_a_claim() -> None:
    provider = FakeProvider([["Your total is 4,999"], ["ok"]])
    agent = agent_with(provider)
    await agent.turn("total?")

    result = agent.correct_last_reply(
        "Let me get you the total.", note="The total was removed"
    )
    await agent.turn("and?")

    assert result is None  # synchronous, edits in place
    sent = provider.messages(-1)
    assert sent[-3] == {"role": "assistant", "content": "Let me get you the total."}
    assert sent[-2] == {"role": "system", "content": "The total was removed"}
    assert agent.chat_ctx.items[1].content == "Let me get you the total."


async def test_correct_last_reply_clears_tool_round_text() -> None:
    provider = FakeProvider(
        [["Checking."] + [tool_call("lookup")], ["It costs 4,999."]]
    )
    agent = lookup_agent(provider)
    await agent.turn("price?")

    agent.correct_last_reply("Checking.")

    request = next(m for m in agent.messages if m.get("tool_calls"))
    assert request["content"] is None
    assert agent.messages[-1] == {"role": "assistant", "content": "Checking."}


async def test_correct_last_reply_adds_reply_when_none_was_recorded() -> None:
    provider = FakeProvider([[tool_call("lookup")], [""]])
    agent = lookup_agent(provider)
    await agent.turn("bye")

    agent.correct_last_reply("Goodbye.")

    assert agent.messages[-1] == {"role": "assistant", "content": "Goodbye."}


def test_correct_last_reply_on_empty_history_without_text_is_a_noop() -> None:
    agent = agent_with(FakeProvider())

    agent.correct_last_reply("")

    assert agent.messages == []


# ---- Per-turn directive is not kept in history ------------------------------


async def test_language_directive() -> None:
    provider = FakeProvider([["a"], ["b"]])
    agent = agent_with(provider)

    await collect(agent.stream("namaste", directive="Reply in Hindi."))
    await collect(agent.stream("thanks"))

    turn3 = provider.messages(0)
    assert turn3[-2:] == [
        {"role": "system", "content": "Reply in Hindi."},
        {"role": "user", "content": "namaste"},
    ]
    turn4 = provider.messages(1)
    assert all(m["content"] != "Reply in Hindi." for m in turn4)
    assert all(m["content"] != "Reply in Hindi." for m in agent.messages)


async def test_request_messages_is_what_stream_sends() -> None:
    provider = FakeProvider([["a"], ["b"]])
    agent = agent_with(
        provider, system_extras=lambda: [{"role": "system", "content": "today"}]
    )
    await collect(agent.stream("hello"))

    expected = agent.request_messages("again", directive="Reply in Hindi.")
    await collect(agent.stream("again", directive="Reply in Hindi."))

    assert provider.messages(1) == expected
    assert expected[-2:] == [
        {"role": "system", "content": "Reply in Hindi."},
        {"role": "user", "content": "again"},
    ]


async def test_system_extras_called_per_request() -> None:
    seen: list[int] = []

    def extras() -> list[dict[str, Any]]:
        seen.append(1)
        return [{"role": "system", "content": f"day {len(seen)}"}]

    provider = FakeProvider([["a"], ["b"]])
    agent = agent_with(provider, system_extras=extras)

    await agent.turn("one")
    await agent.turn("two")

    assert provider.messages(0)[1]["content"] == "day 1"
    assert provider.messages(1)[1]["content"] == "day 2"
    assert provider.messages(1)[0] == {"role": "system", "content": SYSTEM}


# ---- Observation hooks -------------------------------------------------------


async def test_hooks_fire_in_order_with_round_records() -> None:
    events: list[str] = []
    records: list[RoundRecord] = []
    hooks = PromptHooks(
        on_round_start=lambda i: events.append(f"start {i.turn}.{i.round}"),
        on_first_token=lambda i: events.append(f"first {i.turn}.{i.round}"),
        on_round_end=lambda r: (records.append(r), events.append("end")),
        on_tool_start=lambda n: events.append(f"tool+ {n}"),
        on_tool_end=lambda n: events.append(f"tool- {n}"),
    )
    usage = {"usage": {"prompt_tokens": 10, "completion_tokens": 2}}
    provider = FakeProvider([[tool_call("lookup"), usage], ["Hi", " there"]])
    agent = lookup_agent(provider)
    agent.hooks = hooks

    await agent.turn("go")

    assert events == [
        "start 1.1",
        "end",
        "tool+ lookup",
        "tool- lookup",
        "start 1.2",
        "first 1.2",
        "end",
    ]
    first, second = records
    assert first.usage == {"prompt_tokens": 10, "completion_tokens": 2}
    assert first.tool_calls == [
        {"id": "id_lookup_0", "name": "lookup", "arguments": "{}"}
    ]
    assert first.messages == provider.messages(0)
    assert len(second.messages) == len(first.messages) + 2
    assert second.first_token_at is not None
    assert second.started <= second.first_token_at <= second.ended
    assert second.error is None


async def test_tool_only_round_has_no_ttft() -> None:
    records: list[RoundRecord] = []
    provider = FakeProvider([[tool_call("lookup")], ["done"]])
    agent = lookup_agent(provider)
    agent.hooks = PromptHooks(on_round_end=records.append)

    await agent.turn("go")

    assert records[0].first_token_at is None
    assert records[1].first_token_at is not None


async def test_round_record_names_the_model() -> None:
    records: list[RoundRecord] = []
    agent = agent_with(FakeProvider([["hi"]]))
    agent.hooks = PromptHooks(on_round_end=records.append)

    await agent.turn("go")

    assert records[0].model == "fake/model"


async def test_hook_failure_is_contained() -> None:
    def boom(*_: Any) -> None:
        raise ValueError("hook broke")

    hooks = PromptHooks(
        on_round_start=boom,
        on_first_token=boom,
        on_round_end=boom,
        on_tool_start=boom,
        on_tool_end=boom,
        on_activity=boom,
    )
    provider = FakeProvider([[tool_call("lookup")], ["Fine", " reply."]])
    agent = lookup_agent(provider)
    agent.hooks = hooks

    result = await agent.turn("go")

    assert result.text == "Fine reply."
    assert agent.messages[-1]["content"] == "Fine reply."


async def test_on_activity_fires_for_every_chunk() -> None:
    hits: list[int] = []
    usage = {"usage": {"prompt_tokens": 1}}
    # Round 1: 3 delta chunks + usage + done = 5. Round 2: 1 text + done = 2.
    provider = FakeProvider([[tool_call("lookup"), usage], ["x"]])
    agent = lookup_agent(provider)
    agent.hooks = PromptHooks(on_activity=lambda: hits.append(1))

    await agent.turn("go")

    assert len(hits) == 7


async def test_round_end_fires_on_interrupt_and_on_error() -> None:
    records: list[RoundRecord] = []
    agent = agent_with(
        FakeProvider([["a", "b"]]), hooks=PromptHooks(on_round_end=records.append)
    )
    async with aclosing(agent.stream("hi")) as gen:
        async for _ in gen:
            break
    assert len(records) == 1

    class Failing(FakeProvider):
        async def stream(self, messages, tools=None, **opts):
            yield StreamChunk(text="par", tool_call_delta=None, done=False)
            raise ConnectionError("provider down")

    records.clear()
    agent = agent_with(Failing(), hooks=PromptHooks(on_round_end=records.append))
    with pytest.raises(ConnectionError):
        await agent.turn("hi")
    assert isinstance(records[0].error, ConnectionError)
    # The partial text was heard, so it is recorded.
    assert agent.messages[-1] == {"role": "assistant", "content": "par"}


async def test_tool_end_fires_when_a_tool_is_cancelled() -> None:
    gate = asyncio.Event()
    events: list[str] = []

    async def slow(args: dict[str, Any], state: Any) -> str:
        gate.set()
        await asyncio.sleep(10)
        return ""

    agent = agent_with(
        FakeProvider([[tool_call("lookup")]]),
        python_tools={"lookup": slow},
        tool_schemas={"lookup": LOOKUP_SCHEMA},
        hooks=PromptHooks(
            on_tool_start=lambda n: events.append(f"+{n}"),
            on_tool_end=lambda n: events.append(f"-{n}"),
        ),
    )

    await _cancel_while(agent, gate, "go")

    assert events == ["+lookup", "-lookup"]


# ---- Agent-protocol helpers --------------------------------------------------


async def test_assist_and_load_chat_ctx() -> None:
    from superdialog import ChatContext, ChatMessage

    provider = FakeProvider([["a"]])
    agent = agent_with(provider)
    agent.load_chat_ctx(
        ChatContext(
            items=[
                ChatMessage(role="user", content="earlier"),
                ChatMessage(role="assistant", content="reply"),
            ]
        )
    )
    agent.assist("Be brief.")

    await agent.turn("now")

    assert provider.messages(0)[1:] == [
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": "reply"},
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "now"},
    ]


def test_llm_uri_is_resolved(monkeypatch: pytest.MonkeyPatch) -> None:
    from superdialog.agents import prompt_agent

    sentinel = FakeProvider()
    monkeypatch.setattr(prompt_agent, "resolve_llm", lambda uri: sentinel)

    agent = PromptAgent(SYSTEM, "openai/gpt-4o-mini")

    assert agent._provider is sentinel


def test_merge_tool_deltas_drops_nameless_calls() -> None:
    deltas = [
        {"index": 1, "function": {"arguments": "{}"}},
        *tool_call("lookup", {"a": 1}),
    ]

    assert _merge_tool_deltas(deltas) == [
        {"id": "id_lookup_0", "name": "lookup", "arguments": '{"a": 1}'}
    ]


# ── closing round, tool names and hang-ups (ported from supervoice PR 144) ──


def _schema(name: str) -> dict[str, Any]:
    return {"type": "function", "name": name, "parameters": {"type": "object"}}


async def test_no_request_carries_a_stream_option() -> None:
    """A stream flag leaked into the provider's empty-stream retry and crashed it."""
    provider = FakeProvider([[tool_call("lookup")], ["done"]])
    await collect(lookup_agent(provider).stream("go"))

    assert all("stream" not in r["opts"] for r in provider.requests)


async def test_a_self_hosted_closing_round_is_offered_no_tools() -> None:
    provider = FakeProvider([[tool_call("lookup")], ["The price is 499."]])
    agent = agent_with(
        provider,
        python_tools={"lookup": make_tool()},
        tool_schemas={"lookup": LOOKUP_SCHEMA},
        closing_round_tools=False,
    )
    agent.MAX_TOOL_ROUNDS = 1

    assert "".join(await collect(agent.stream("price?"))) == "The price is 499."
    assert provider.requests[0]["tools"]
    closing = provider.requests[1]
    assert closing["tools"] is None and "tool_choice" not in closing["opts"]


async def test_a_tool_call_written_as_text_is_never_spoken_or_kept() -> None:
    provider = FakeProvider(
        [[tool_call("lookup")], ["Your slot is booked. ", "call:", 'book{"id": 7}']]
    )
    agent = lookup_agent(provider)
    agent.MAX_TOOL_ROUNDS = 1

    spoken = "".join(await collect(agent.stream("book it")))

    assert spoken == "Your slot is booked. "
    assert "call:" not in agent.messages[-1]["content"]


async def test_a_held_tail_that_is_not_a_call_is_spoken() -> None:
    provider = FakeProvider([[tool_call("lookup")], ["Please ca", "ll me back."]])
    agent = lookup_agent(provider)
    agent.MAX_TOOL_ROUNDS = 1

    assert "".join(await collect(agent.stream("x"))) == "Please call me back."


async def test_a_hyphenated_name_runs_the_registered_tool() -> None:
    calls: list[dict[str, Any]] = []
    provider = FakeProvider([[tool_call("lookup-item", {"q": 1})], ["Found."]])
    agent = agent_with(
        provider,
        python_tools={"lookup_item": make_tool("ok", calls)},
        tool_schemas={"lookup_item": _schema("lookup_item")},
    )

    await collect(agent.stream("find it"))

    assert calls == [{"q": 1}]
    request = next(m for m in agent.messages if m.get("tool_calls"))
    assert request["tool_calls"][0]["function"]["name"] == "lookup_item"


@pytest.mark.parametrize("called", ["Get_Docs", "GET-DOCS", " get_docs ", "get-docs"])
async def test_a_case_or_space_variant_runs_the_registered_tool(called: str) -> None:
    calls: list[dict[str, Any]] = []
    provider = FakeProvider([[tool_call(called, {"q": 1})], ["Found."]])
    agent = agent_with(
        provider,
        python_tools={"get_docs": make_tool("ok", calls)},
        tool_schemas={"get_docs": _schema("get_docs")},
    )

    await collect(agent.stream("find it"))

    assert calls == [{"q": 1}]
    request = next(m for m in agent.messages if m.get("tool_calls"))
    assert request["tool_calls"][0]["function"]["name"] == "get_docs"


async def test_an_exact_name_beats_a_case_match() -> None:
    exact: list[dict[str, Any]] = []
    other: list[dict[str, Any]] = []
    provider = FakeProvider([[tool_call("Get_Docs", {"q": 1})], ["Found."]])
    agent = agent_with(
        provider,
        python_tools={
            "Get_Docs": make_tool("a", exact),
            "get_docs": make_tool("b", other),
        },
        tool_schemas={"Get_Docs": _schema("Get_Docs"), "get_docs": _schema("get_docs")},
    )

    await collect(agent.stream("find it"))

    assert exact == [{"q": 1}] and other == []


async def test_an_unmatched_name_is_still_unknown() -> None:
    calls: list[dict[str, Any]] = []
    provider = FakeProvider([[tool_call("get_docs_v2")], ["Sorry."]])
    agent = agent_with(
        provider,
        python_tools={"get_docs": make_tool("ok", calls)},
        tool_schemas={"get_docs": _schema("get_docs")},
    )

    await collect(agent.stream("find it"))

    assert calls == []


def _ends_call(name: str, content: str) -> bool:
    return name == "end_call" and json.loads(content).get("status") == "ending_call"


async def test_a_successful_hang_up_stops_the_turn() -> None:
    provider = FakeProvider([["Goodbye! ", tool_call("end_call")], ["extra round"]])
    agent = agent_with(
        provider,
        python_tools={"end_call": make_tool({"status": "ending_call"})},
        tool_schemas={"end_call": _schema("end_call")},
        ends_call=_ends_call,
    )

    spoken = await collect(agent.stream("that's all"))

    assert len(provider.requests) == 1
    assert "extra round" not in "".join(spoken)


async def test_a_refused_hang_up_keeps_the_turn_going() -> None:
    provider = FakeProvider([[tool_call("end_call")], ["Anything else?"]])
    agent = agent_with(
        provider,
        python_tools={"end_call": make_tool({"status": "refused"})},
        tool_schemas={"end_call": _schema("end_call")},
        ends_call=_ends_call,
    )

    assert "".join(await collect(agent.stream("bye"))) == "Anything else?"
    assert len(provider.requests) == 2
