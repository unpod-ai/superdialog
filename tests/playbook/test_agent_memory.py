"""PlaybookAgent with an in-process memory: one lookup per caller turn."""

from __future__ import annotations

import asyncio
import time
from contextlib import aclosing

import pytest

from superdialog.memory import MemoryQuery, MemoryResult
from superdialog.playbook import PlaybookAgent
from superdialog.playbook.events import EnvWriteEvent
from superdialog.playbook.models import Playbook
from superdialog.playbook.talker import StreamsLLM
from tests.playbook.test_agent import _IDLE_VERDICT, SlowStreamLLM, SpyStreamLLM
from tests.playbook.test_director import CannedLLM
from tests.playbook.test_models import MINIMAL_YAML
from tests.playbook.test_toolexec import FakeHttp

PASSAGE = "The pool is open from 9 am to 6 pm."
FOUND = MemoryResult(PASSAGE)


class FakeMemory:
    """Gives ``result`` after ``delay`` seconds, or raises ``error``."""

    def __init__(
        self,
        result: MemoryResult | None = FOUND,
        delay: float = 0.0,
        error: Exception | None = None,
    ) -> None:
        self.result, self.delay, self.error = result, delay, error
        self.queries: list[MemoryQuery] = []
        self.remembered: list[tuple[str, str]] = []
        self.cancelled = 0

    async def recall(self, query: MemoryQuery) -> MemoryResult | None:
        self.queries.append(query)
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if self.error is not None:
            raise self.error
        return self.result

    def remember(self, user_text: str, agent_reply: str) -> None:
        self.remembered.append((user_text, agent_reply))


def _agent(
    memory: FakeMemory | None = None,
    talker: StreamsLLM | None = None,
    memory_timeout: float = 0.5,
) -> tuple[PlaybookAgent, SpyStreamLLM]:
    spy = SpyStreamLLM(["Which", " city?"])
    agent = PlaybookAgent(
        playbook=Playbook.from_yaml(MINIMAL_YAML),
        talker_llm=talker or spy,
        director_llm=CannedLLM(_IDLE_VERDICT),
        http=FakeHttp([]),
        memory=memory,
        memory_timeout=memory_timeout,
    )
    agent.runtime.log.append(
        EnvWriteEvent(key="API_BASE_URL", value="https://api.test")
    )
    return agent, spy


async def test_found_passages_go_just_before_the_callers_latest_message() -> None:
    memory = FakeMemory()
    agent, talker = _agent(memory)
    await agent.turn("when is the pool open")
    messages = talker.prompts[-1]
    assert messages[-1] == {"role": "user", "content": "when is the pool open"}
    assert messages[-2]["role"] == "system" and PASSAGE in messages[-2]["content"]
    assert "or in the Reference passages" in messages[0]["content"]
    [query] = memory.queries
    assert (query.kind, query.text) == ("turn", "when is the pool open")


async def test_a_turn_not_searched_adds_no_passages() -> None:
    memory = FakeMemory(result=None)
    agent, talker = _agent(memory)
    await agent.turn("my cousin came along")
    assert len(memory.queries) == 1  # asked, and it chose not to search
    messages = talker.prompts[-1]
    assert [m["role"] for m in messages].count("system") == 1
    assert "follow the rule given with the Reference" in messages[0]["content"]


@pytest.mark.parametrize(
    "memory", [FakeMemory(error=RuntimeError("down")), FakeMemory(delay=5)]
)
async def test_a_failed_or_slow_lookup_says_it_is_still_checking(
    memory: FakeMemory,
) -> None:
    agent, talker = _agent(memory, memory_timeout=0.05)
    started = time.perf_counter()
    await agent.turn("when is the pool open")
    assert time.perf_counter() - started < 1
    block = talker.prompts[-1][-2]["content"]
    assert "say you are checking" in block and PASSAGE not in block


async def test_without_a_memory_the_prompt_is_as_before() -> None:
    agent, talker = _agent()
    await agent.turn("hello")
    assert "Reference passages" not in str(talker.prompts)
    assert talker.prompts[-1][0]["content"].endswith(
        "Only state facts present in Known information or Reference data; "
        "if asked something not there, say you are checking."
    )


async def test_the_memory_is_told_once_what_was_said() -> None:
    memory = FakeMemory()
    agent, _ = _agent(memory)
    await agent.turn("hello")
    assert memory.remembered == [("hello", "Which city?")]


async def test_a_barge_in_remembers_only_what_was_heard() -> None:
    memory = FakeMemory()
    agent, _ = _agent(memory, talker=SlowStreamLLM(["Which", " city", " please?"]))
    async with aclosing(agent.stream_turn("hello")) as chunks:
        async for chunk in chunks:
            if chunk.text:
                break
    assert memory.remembered == [("hello", "Which")]


async def test_a_barge_in_during_the_lookup_stops_it() -> None:
    memory = FakeMemory(delay=5)
    agent, _ = _agent(memory, memory_timeout=10)
    turn = asyncio.create_task(agent.turn("when is the pool open"))
    await asyncio.sleep(0.05)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.sleep(0.01)
    assert memory.cancelled == 1
    assert memory.remembered == [("when is the pool open", "")]


async def test_the_greeting_asks_the_memory_for_a_greeting() -> None:
    memory = FakeMemory()
    agent, talker = _agent(memory)
    async for _ in agent.greet():
        pass
    await asyncio.sleep(0)
    assert [q.kind for q in memory.queries] == ["greeting"]
    assert PASSAGE in str(talker.prompts[-1])


async def test_an_everyday_answer_to_a_slot_question_is_not_looked_up() -> None:
    memory = FakeMemory()
    agent, talker = _agent(memory)
    await agent.turn("when is the pool open")
    await agent.turn("ok")  # to "Which city?", while the step still needs details
    assert [q.text for q in memory.queries] == ["when is the pool open"]
    assert PASSAGE not in str(talker.prompts[-1])


class LateFirstReply(SpyStreamLLM):
    """The first reply starts late, so the caller can go on before it."""

    def __init__(self) -> None:
        super().__init__(["Which", " city?"])
        self.late = True

    async def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        if self.late:
            self.late = False
            await asyncio.sleep(5)
        async for c in super().stream(messages, **kwargs):
            yield c


async def test_a_turn_that_grew_uses_the_same_passages() -> None:
    memory = FakeMemory()
    talker = LateFirstReply()
    agent, _ = _agent(memory, talker=talker)
    first = asyncio.create_task(agent.turn("when is the pool"))
    await asyncio.sleep(0.05)  # the lookup is done; no reply has started
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    await agent.turn("open")
    assert [q.text for q in memory.queries] == ["when is the pool"]
    assert PASSAGE in str(talker.prompts[-1])
