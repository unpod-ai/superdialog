# VoiceEnv: playbook introspector + coverage scenario generator

**Status:** draft for review · **Date:** 2026-12-08 · **Branch:** `superdialog-main`
**Repo:** superdialog only (no supervoice change) · **Source plan:** "Building a
Voice-Agent RL Environment for Superdialog" (PDF), foundation phase.

## Problem

VoiceEnv can run, judge and score `voiceenv/v1` scenarios, but every scenario is
hand-written. Nothing tells us which parts of a playbook a scenario set exercises,
so a branch, terminal outcome or interrupt can go untested indefinitely. The PDF's
main differentiator — derive the agent's state space statically, then generate
coverage-oriented scenarios — is not built.

Concrete evidence the gap matters: compiling
`supervoice/playground/examples/playbooks/sunrise_hospital_appointment.simple.yaml`
shows the fallback steps (`emergency_redirect`, `existing_appointment_query`,
`out_of_scope`, `not_interested`) are chained **linearly after a successful booking**
(`capture_readback → emergency_redirect → … → deliver_closing`) because they are
not marked `terminal`. A coverage pass would flag this immediately.

## Goal

```
superdialog eval inspect  <playbook.yaml> -o manifest.json
superdialog eval generate manifest.json --coverage all -o <env>/scenarios/
superdialog eval run --env <env>          # existing
superdialog eval coverage <run-id>        # new: targets hit / missed
```

Acceptance: a playbook compiles into a reproducible scenario matrix; every
checkpoint, edge and terminal outcome maps to at least one scenario; after a run,
coverage is measured from logged `AdvanceEvent`s, not assumed.

## Non-goals (this change)

Audio/telephony transports, LLM adversarial generation, regression-from-production
mining, sandbox fixture authoring, OpenEnv/ART. Prompt (`kind: prompt`) agents have
no structure to introspect and are out of scope.

## Design

### 1. `AgentManifest` — `voiceenv/manifest.py` (core, no playbook import)

Framework-neutral pydantic model, frozen, `extra="forbid"`:

| Field | Content |
|---|---|
| `agent_id`, `version_hash` | playbook id + YAML fingerprint (same `<id>@<fp>` as `PlaybookAgent.ref`) |
| `initial` | initial checkpoint ref |
| `nodes[]` | `ref, goal, terminal, outcome, gate, slots[{name,type,required,gate,values}], on_enter[], pipeline, turn_budget` |
| `edges[]` | `src, dst, kind, when, requires[]` — kind ∈ `expr, llm, auto, pipeline, failure, budget, interrupt, resume, silence` |
| `tools[]` | `id, method, tier, args schema` (URLs/env never copied — no secrets) |
| `policies` | `never_say[]` per node, silence policy, interrupt ids |

Edges are derived exactly as the runtime fires them: `advance_when` (first rule of an
`auto` node = `auto`), pipeline `on` targets and `on_exhaust`, `on_failure`,
turn-budget fallback (`on_failure` or `next_checkpoint_id`), every interrupt from
every non-terminal node, `silence.then` from every non-terminal node.

### 2. Introspector — in `voiceenv/adapters/superdialog.py`

`introspect(source: str, agent_id: str) -> AgentManifest`. Compiles with
`make_editable(source).compile()` (the platform's own path, so simple/full behave
identically). Lives in the adapter because `tests/voiceenv/test_boundary.py`
allows only that file to import `superdialog.playbook`. Static, no LLM.

Static findings emitted alongside the manifest (`manifest.findings[]`):
unreachable nodes, terminal outcomes with no path, non-terminal dead ends,
"fallback-looking" nodes reachable only by a happy-path edge (the sunrise case),
interrupts targeting the same node they fire from.

### 3. Coverage compiler — `voiceenv/coverage.py` (core)

`targets(manifest, level) -> list[CoverageTarget]`, deterministic and ordered:

- `outcome` — one per terminal outcome (shortest path from `initial`, BFS)
- `edge` — one per edge not already covered by an outcome path (`--coverage all`)
- `slot_missing` — per required slot: caller withholds it; expect no advance
- `tool_failure` — per pipeline with a `failed`/`on_exhaust` branch
- `interrupt` — per interrupt, fired from the deepest node on the main path
- `silence`, `budget` — when the policy exists

Each target carries `path: list[edge]` and `mutations: list[str]`.

### 4. Scenario generator — `voiceenv/generate.py` (core)

Target → `EpisodeSpec` skeleton, fully deterministic:

- `id = <agent>.<kind>.<dst>`; `seed = int(sha256(id))[:8]`; `clock` from `--clock`
- `user.goal` / `decision_tree.resolution_condition` built from the path's node
  goals and edge `when` text; `failure_condition` from the competing outcome
- `user.facts` — one placeholder per slot on the path, typed from the slot
  (`date` → a date after `clock`, `enum` → first value, `str` → `"<slot name>"`)
- `world.tools: none` (grade C) unless `--fixture` given; `oracle.forbidden` from
  `never_say`; `budgets.max_turns = len(path)*4 + 4`
- new optional `coverage:` block (below)

`--llm <model>` (optional) only rewrites persona/opening/fact values for realism;
it never changes `coverage`, path or decision tree (PDF: LLM after deterministic).

### 5. Spec change — `EpisodeSpec.coverage`

```yaml
coverage:
  target: interrupt
  path: [main.greeting>main.identify_caller, …]
  mutations: [caller_says_goodbye_mid_capture]
  manifest_hash: sha256:…
```

**Hash compatibility:** `spec_hash` dumps every field, so adding a field with a
`None` default would change the hash of every existing spec. Fix: dump with
`exclude_none=True` for `coverage` only (or exclude defaults), plus a test pinning
an existing spec's hash.

### 6. Coverage report — `superdialog eval coverage <run-id>`

Reads `records/*/trial_*/events.jsonl`, collects `advance` events, marks each
manifest edge hit/missed, prints: edges hit %, outcomes reached, targets whose
scenario passed but never traversed the intended edge (generator or agent drift).

## Testing

- manifest: booking.yaml golden (5 nodes, 10 edges incl. pipeline/on_exhaust,
  interrupt ×3, silence ×3); simple-format fixture; secret-free (no env/URLs)
- findings: synthetic dead end, unreachable node, sunrise-style fallback chain
- coverage: every edge in ≥1 target at `all`; deterministic order across runs
- generator: output loads with `load_spec`; same input → same bytes; `spec_hash`
  of pre-existing specs unchanged
- boundary test still passes (introspector only in the adapter)
- end-to-end: generate for booking.yaml → `eval run --env` with fakes → coverage report

## Risks / open questions

1. Simple-format slots are all `str`; generated facts are placeholders until the
   `--llm` pass or a human edits them. Acceptable for coverage, weak for realism.
2. Interrupt edges multiply (N nodes × M interrupts). Default `--coverage outcomes,
   interrupts-once` keeps the matrix small; `all` is opt-in.
3. LLM rules (`judge: llm`) can't be forced; a scenario only *aims* at an edge.
   The coverage report is the source of truth, not the generator.
4. Should findings fail CI? Proposal: report-only now, `--strict` later.
