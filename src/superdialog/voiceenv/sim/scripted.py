"""ScriptedUser: replays fixed caller turns, for deterministic regressions."""

from typing import Any

from . import Conversation, UserTurn


class ScriptedUser:
    """Sends ``turns`` in order, then hangs up.

    The agent's replies never change what is sent, so two runs against the
    same agent send identical user turns.
    """

    def __init__(self, turns: list[str]) -> None:
        self.turns = tuple(turns)
        self._next = 0

    async def next_turn(self, conversation: Conversation) -> UserTurn:
        """Return the next scripted line, or ``end_call`` once they run out."""
        if self._next >= len(self.turns):
            return UserTurn("", action="end_call")
        text = self.turns[self._next]
        self._next += 1
        return UserTurn(text)

    @classmethod
    def from_traversal(cls, traversal: dict[str, Any]) -> "ScriptedUser":
        """Build from a saved traversal JSON (``from_traversal`` output).

        Same rule as ``playbook.eval.traversal_to_scripted_user``: steps that
        share a turn contribute that turn's utterance once. Re-implemented
        on the plain JSON because the core may not import the playbook.
        """
        turns: list[str] = []
        seen: set[int] = set()
        for step in traversal.get("traversal", []):
            text, turn = step.get("user_message"), step.get("turn")
            if not text or turn in seen:
                continue
            if turn is not None:
                seen.add(turn)
            turns.append(text)
        return cls(turns)
