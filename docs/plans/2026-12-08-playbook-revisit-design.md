# Playbook revisit: dependency-aware backtracking on a late correction

**Status:** draft for review · **Date:** 2026-12-08 · **Base:** `superdialog-main`
**Repo:** superdialog (engine). supervoice picks it up on the next superdialog bump.
**Related:** `2026-12-08-voiceenv-introspector-coverage-design.md` (shares the
dependency index).

## Problem

A caller on node 9 of a 10-node playbook changes a detail that node 5 collected.
Wanted behaviour:

1. Update the value (jump to node 5 and ask once only if the new value was not given).
2. Of nodes 6–8, re-run **only** those that use the changed value, quickly — no
   re-asking unless their own answer became invalid. Skip the rest.
3. Return to node 9. With no dependents this is effectively 5 → 9.

Today (verified on `superdialog-main`):

| Need | Current behaviour |
|---|---|
| Write the new value from node 9 | Works: the Director accepts slots declared on another checkpoint (`director.py:1073`). Soft slots are overwritten. **A confirmed hard slot is not**: the new write lands `provisional` and the fold never downgrades confirmed (`state.py:199-204`), so the correction is silently dropped. |
| Go to the owner node and come back | Only through an author-written `resume: true` interrupt per correction type. Nothing maps "slot changed" → owner node. |
| Clear dependents | `invalidates`, one level deep, declared by hand (`state.py:214`). |
| Fast pass through 6–8 | Partial: `_quiesce` (`runtime.py:527`) re-evaluates expr rules on each re-entered node with no LLM (max 8 hops) and does not re-speak a line when the caller had no turn there. Simple-format steps with required slots get a `slots.x is not None` expr rule, so a fully-filled chain fast-forwards. It **stops** at any node whose only rule is `judge: llm`, and a node with a `pipeline` **re-runs its tools** on every entry (`runtime.py:552,831`) even if its inputs did not change. |

## Design

Opt-in: `policies.revisit: auto` (playbook) and/or `revisit: false` on a slot to
exclude it. Unset ⇒ today's behaviour exactly.

### 1. Dependency index (static, built at `Playbook` validation)

Per checkpoint:

- `writes`: its declared slots, plus `slot_updates` of its tools.
- `reads`: slot names referenced by `requires`, expr rule text (`slots.X`), and
  Jinja in `guidance`, `say_verbatim`, tool `url`/`headers`/`body` — parsed with
  the sandboxed Jinja AST (`meta.find_undeclared_variables` + attribute walk), not
  regex.
- `produces` / `consumes`: tool `store_response_as` keys and `results.Y` references,
  so "node 7's tool used `date`" makes node 7 depend on `date` transitively.
- `owner(X)`: the first checkpoint in journey order that writes X.

Exposed as `Playbook.dependency_index` and reused by the VoiceEnv introspector.

### 2. Trigger (state fold)

A `SlotWriteEvent` whose key already holds a **different** filled value and whose
owner is a **completed** checkpoint other than the current one emits a
`RevisitEvent(slot, old, new, owner, affected[])`, where `affected` = completed
checkpoints after `owner` (in completion order) whose `reads`/`consumes` closure
contains the slot. `invalidates` is applied as today.

Hard slots: a correction to a confirmed hard slot writes `provisional` **and**
marks it `needs_reconfirm`; the owner node is then always in the replay set so the
caller confirms the new value.

### 3. Runtime: `PlaybookRuntime._revisit()`

Called from `on_user_text` after Director slot writes and before advancement:

1. **No new value captured** (caller said "change the date" without a date) →
   push current checkpoint on `resume_stack`, enter `owner`; normal turn asks.
2. **Value captured** → no detour. For each `affected` node in order, replay:
   - tools/pipeline: re-run only if a consumed input changed **and** the tool is
     `tier: reversible` (or unset + idempotent method). `compensable` /
     `irreversible` → stop and let the Talker ask ("shall I move your booking?");
     the existing interception guard enforces this.
   - rules: evaluate expr rules; slots the node owns still filled and valid ⇒ skip
     silently. A node-owned slot invalidated ⇒ **stop here**, make it current with
     the remaining replay queue stored, and the Talker asks only for that slot.
3. Queue empty ⇒ return to the original checkpoint with a one-line steer
   ("updated date to Saturday; booking moved"). No dependents ⇒ zero hops, the
   caller stays on node 9 (the "5 → 9" case).

Replay hops are counted separately from `_max_hops` (skips are free; only re-run
nodes count) and capped by `policies.revisit_max_nodes` (default 6).

### 4. Events and observability

New `RevisitEvent` and `ReplayEvent(checkpoint, action: skipped|rerun|stopped)`
in the log, translated by the VoiceEnv adapter so the coverage report can show
late-correction paths.

## Testing

10-node fixture playbook (`tests/playbook/fixtures/revisit_10.yaml`):

- change at 9, value given, no dependents → no hops, no tool calls, stays on 9
- one dependent with reversible tool → tool re-runs once, no re-ask, back to 9
- dependent whose owned slot becomes invalid → stops there, asks once, resumes
- dependent with irreversible tool → interception asks before re-run
- value not given → detour to owner, ask, replay, resume
- confirmed hard slot corrected → re-confirmation, not silently dropped
- `revisit` unset → event log identical to today (golden replay)
- dependency index: Jinja/expr/tool-result reads detected; secrets not read

## Risks

1. Jinja read detection misses dynamic keys (`slots[name]`) — fall back to
   "depends on all slots" for that node (safe, slower).
2. LLM-judged nodes have no deterministic pass check; replay treats them as
   "skip unless a read slot changed", then defers to the next live turn.
3. Interaction with Supervisor `rewind`: revisit runs first; Supervisor sees the
   replay events and should not double-correct (add a cooldown).
