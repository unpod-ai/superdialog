"""AdaptiveLLMUser: a goal-driven caller on EVA's decision-tree prompt."""

import json
from datetime import datetime
from typing import Any

from superdialog.llm.provider import LLMProvider

from ..prompts import bullets, render
from ..spec import UserSpec
from . import Conversation, UserTurn

# EVA's user-simulator tools, as OpenAI function definitions.
USER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "end_call",
            "description": (
                "End the call. Use it once your goal is resolved or has failed, "
                "after your brief goodbye."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "keep_listening",
            "description": (
                "Say nothing this turn and let the agent continue, e.g. while "
                "it is still looking something up."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def system_prompt(user: UserSpec, clock: datetime) -> str:
    """Render EVA's user-simulator prompt for this spec's caller."""
    tree = user.decision_tree
    return render(
        "user_simulator.system_prompt",
        user_persona=f"{user.persona.behavior}\nSpeak in {user.persona.language}.",
        high_level_user_goal=user.goal,
        must_have_criteria=bullets(tree.must_have_criteria),
        nice_to_have_criteria=bullets(tree.nice_to_have_criteria),
        negotiation_behavior=bullets(tree.negotiation_behavior),
        resolution_condition=tree.resolution_condition,
        failure_condition=tree.failure_condition,
        escalation_behavior=tree.escalation_behavior or "None.",
        edge_cases=bullets(tree.edge_cases),
        information_required=json.dumps(user.facts, indent=2, default=str),
        starting_utterance=user.opening or "Hello",
        current_date_time=clock.isoformat(),
    )


def _tool_name(call: dict[str, Any]) -> str:
    """Tool name from either the OpenAI or the flattened tool-call shape."""
    return str(call.get("name") or (call.get("function") or {}).get("name") or "")


class AdaptiveLLMUser:
    """Plays the spec's caller with an LLM and ends the call via ``end_call``.

    The user LLM sees the agent as ``user`` and itself as ``assistant``, the
    same inversion ``eval.runner.drive_journey`` uses. ``opts`` (e.g. a
    temperature or seed) pass through to every completion.
    """

    def __init__(
        self,
        user: UserSpec,
        llm: LLMProvider,
        *,
        clock: datetime,
        opts: dict[str, Any] | None = None,
    ) -> None:
        self.system = system_prompt(user, clock)
        self._llm = llm
        self._opts = opts or {}

    async def next_turn(self, conversation: Conversation) -> UserTurn:
        """Ask the user LLM for its next line or tool call."""
        messages = [{"role": "system", "content": self.system}] + [
            {
                "role": "user" if m["role"] == "agent" else "assistant",
                "content": m["content"],
            }
            for m in conversation
        ]
        result = await self._llm.complete(messages, tools=USER_TOOLS, **self._opts)
        text = (result.text or "").strip()
        names = {_tool_name(c) for c in result.tool_calls}
        if "end_call" in names:
            return UserTurn(text, action="end_call")
        if "keep_listening" in names and not text:
            return UserTurn("", action="keep_listening")
        return UserTurn(text)
