"""Director-side pipeline runner: ordered tool steps with typed result branches."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from pydantic import BaseModel, Field

from .events import Event, EventLog, ToolCallEvent, ToolResultEvent
from .models import Playbook, RetrySpec, ToolSpec
from .state import ConversationState, cancels, track_sent
from .toolexec import ToolExecutor, skips


class PipelineResult(BaseModel):
    ok: bool = True
    advance_to: str | None = None
    events: list[Event] = Field(default_factory=list)
    error_slot: dict[str, str] = Field(default_factory=dict)
    # An irreversible request may have gone through. ``advance_to`` is then the
    # author's failure route, for a step without ``on_failure``.
    unknown: bool = False


def _refold(
    pb: Playbook, state: ConversationState, events: list[Event]
) -> ConversationState:
    """Overlay pipeline-internal events so later steps see results/env updates.

    Only results and env are overlaid. A tool's ``slot_updates`` may emit a
    SlotWriteEvent, but slots are deliberately NOT overlaid mid-pipeline (slot
    confirmation is the Director's domain); such writes land when the caller
    applies ``result.events`` to the log at pipeline end. A later step needing
    the value within the same pipeline should read it from env, not the slot.
    """
    log = EventLog()
    for e in events:
        log.append(e.model_copy(update={"version": 0}))
    overlay = ConversationState.fold(log)
    merged = state.model_copy(deep=True)
    merged.tool_results.update(overlay.tool_results)
    merged.env.update(overlay.env)
    for tool, n in overlay.tool_call_counts.items():
        merged.tool_call_counts[tool] = merged.tool_call_counts.get(tool, 0) + n
        merged.failed_tools.pop(tool, None)
    merged.failed_tools.update(overlay.failed_tools)
    for tool, n in overlay.times_done.items():
        merged.times_done[tool] = merged.times_done.get(tool, 0) + n
    merged.unsure_tools |= overlay.unsure_tools
    sending: dict[str, ToolCallEvent] = {}
    for e in events:
        track_sent(merged.sent, sending, e, cancels(pb), merged.slots)
    return merged


def _spent(tool: ToolSpec, state: ConversationState) -> ToolResultEvent | None:
    """The failure of a ``run_once`` tool that may not be tried again. Skipping
    it must not pass for a success: a declined charge would book for free."""
    if not tool.run_once or tool.id not in state.failed_tools:
        return None
    if skips(tool.model_copy(update={"run_once": False}), state):
        return None  # its ``when`` no longer asks for it
    return ToolResultEvent(tool=tool.id, ok=False, status=state.failed_tools[tool.id])


#: Asked before every request, with the state it would be sent from.
StopBefore = Callable[[ToolSpec, ConversationState], Awaitable[bool]]


async def _never(tool: ToolSpec, state: ConversationState) -> bool:
    return False


class PipelineRunner:
    def __init__(self, playbook: Playbook, executor: ToolExecutor) -> None:
        self._pb = playbook
        self._ex = executor

    async def _execute_with_middleware(
        self,
        tool_id: str,
        state: ConversationState,
        stop_before: StopBefore,
    ) -> tuple[list[Event], bool]:
        events = await self._ex.execute(self._pb.tool(tool_id), state)
        mw = self._pb.middleware
        result = next((e for e in events if isinstance(e, ToolResultEvent)), None)
        if (
            mw
            and result is not None
            and result.status == mw.on_status
            and not result.unknown
        ):
            refresh_events = await self._ex.execute(
                self._pb.tool(mw.refresh_with), state
            )
            # Replay state overlays only the refresh events; a run_once tool
            # that 401s is intentionally replayed (real-log count converges
            # after the caller appends these events).
            state = _refold(self._pb, state, refresh_events)
            if await stop_before(self._pb.tool(tool_id), state):
                return [*events, *refresh_events], True
            replay_events = await self._ex.execute(self._pb.tool(tool_id), state)
            return [*events, *refresh_events, *replay_events], False
        return events, False

    async def run(
        self,
        pipeline_id: str,
        state: ConversationState,
        stop_before: StopBefore = _never,
        done: list[Event] | None = None,
    ) -> PipelineResult:
        """Run a pipeline's steps in order and report the outcome.

        ``stop_before`` is asked before every request; True abandons the run.

        The returned ``result.events`` are NOT yet in any log: the caller
        must append them to the real event log (including middleware refresh
        events, so a refreshed token outlives the run). They are put in ``done``
        as they come in, for when the run is cancelled. Error reporting is
        asymmetric: typed ``http_<code>`` branches are author-handled and
        leave ``error_slot`` empty, while retry-exhaust and no-branch
        failures set ``error_context``.
        """
        spec = self._pb.pipeline(pipeline_id)
        result = PipelineResult()
        result.events = done if done is not None else []
        for step in spec.steps:
            attempts = 0
            outcome: str | None = None
            last: ToolResultEvent | None = None
            while True:
                if await stop_before(self._pb.tool(step.tool), state):
                    result.ok = False
                    return result
                events, stopped = await self._execute_with_middleware(
                    step.tool, state, stop_before
                )
                result.events.extend(events)
                if stopped:
                    result.ok = False
                    return result
                state = _refold(self._pb, state, events)
                last = next(
                    (e for e in reversed(events) if isinstance(e, ToolResultEvent)),
                    _spent(self._pb.tool(step.tool), state),
                )
                if last is None:  # skipped (when/run_once): treat as ok-continue
                    outcome = "continue"
                    break
                key = (
                    "ok"
                    if last.ok
                    else f"http_{last.status}"
                    if last.status
                    else "failed"
                )
                target = step.on.get(key)
                if target is None:
                    target = step.on.get("ok" if last.ok else "failed")
                guarded = bool(self._pb.tool(step.tool).requires)
                if last.unknown and (guarded or target != "continue"):
                    if isinstance(target, RetrySpec):
                        target = target.on_exhaust
                    result.ok, result.unknown = False, True
                    result.advance_to = None if target == "continue" else target
                    result.error_slot = {
                        "error_context": f"{pipeline_id}:{step.tool}: result unknown"
                    }
                    return result
                if isinstance(target, RetrySpec):
                    if attempts < target.retry:
                        attempts += 1
                        continue
                    result.ok = False
                    result.advance_to = target.on_exhaust
                    result.error_slot = {"error_context": f"{pipeline_id}:{step.tool}"}
                    return result
                outcome = (
                    target if target is not None else ("continue" if last.ok else None)
                )
                break
            if outcome is None:  # failure with no branch: stop, report
                result.ok = False
                result.error_slot = {"error_context": f"{pipeline_id}:{step.tool}"}
                return result
            if outcome != "continue":
                result.ok = last is None or last.ok
                result.advance_to = outcome
                return result
        return result
