# 11 — Typed-decision router (Ringg technique)

Decisions in superdialog (which edge, which checkpoint, which interrupt, is it a
goodbye, what slot values did the caller state) move off the general LLM and onto
[`RinggAI/ringg-router-e2b`](https://huggingface.co/RinggAI/ringg-router-e2b), a 5B
Gemma-4 fine-tune trained for exactly this: typed `choice` / `noul` decisions and
field extraction, multilingual Indic + code-mixed. The LLM stays as the fallback
and keeps writing all speech.

Same design as TypeSafe's Jev ("System One" model): state + typed questions in,
typed answer + probability out, code acts on the answer, low confidence escalates
to the slow model. Ringg is the open-weights, self-hosted, Indic-trained version
(its training data includes Open-Jev / jev-bench).

## What changes, what does not

| Decision | Before | After (`DECISION_ROUTER_MODE=primary`) |
|---|---|---|
| Machine: edge / criteria / slots (`CriteriaJudge`) | 1 big LLM JSON call | `DecisionCriteriaJudge`: parallel Ringg calls → `CriteriaResult` |
| Machine: router-node chain (`_evaluate_router`) | LLM via same judge | same Ringg judge (deterministic short-circuit still first) |
| Machine: STAY reply text | from the judge's `response` field | `adapter.generate_reply` (existing fallback path) |
| Director: verdict (`slots/advance/interrupt`) | 1 big LLM JSON call | `TypedDecider.verdict` → same dict |
| Director: goodbye confirm (`_classify_goodbye`) | LLM binary call | Ringg `noul` |
| Talker (all speech) | LLM | LLM, unchanged |
| All guards after the verdict (junk, anchor, candidate ids, requires, goodbye backstops, wrap guard, self-loop ceiling) | code | code, unchanged — they run on Ringg's answer |

Env unset ⇒ the old behaviour (`Director._verdict` → `_llm_verdict`, the old
code block moved verbatim; `LLMAdapter` builds a plain `CriteriaJudge`).

## Files

| File | Role |
|---|---|
| `src/superdialog/llm/decision.py` | `DecisionClient`: `choice()` / `noul()`, prefill, stop tokens, logprob → `prob`, env config |
| `src/superdialog/machine/decision_judge.py` | `DecisionCriteriaJudge`: flow-node decisions, LLM fallback, shadow |
| `src/superdialog/playbook/decider.py` | `TypedDecider`: Director verdict dict + goodbye |
| `src/superdialog/playbook/director.py` | `decider=` param; `_verdict` (Ringg → LLM) / `_llm_verdict` split |
| `src/superdialog/playbook/runtime.py` | wires `TypedDecider.from_env()` |
| `src/superdialog/machine/adapters/llm_adapter.py` | `_default_judge` wires `DecisionCriteriaJudge` from env |
| `tests/llm/test_decision.py` | fake-vLLM tests for all three layers |
| `src/superdialog/llm/decisions_api.py` | `DecisionsApiClient`: hosted Jev / Gemini Decision backends |
| `src/superdialog/llm/decision_replay.py`, `scripts/decision_replay.py` | offline replay test on a labelled set |
| `tests/llm/test_decisions_api.py`, `tests/llm/test_decision_replay.py` | fake-API and replay tests |

## Execution path

### A. Playbook turn (PlaybookAgent → Director)

```
caller speaks ─► STT final ─► PlaybookAgent.turn
                                 ├─► Talker (LLM stream) speaks speculatively
                                 └─► Director.evaluate(state)            [detached task]
                                       1. _expr_advance            (code, 0 model calls)
                                       2. _bare_affirmation_advance(code)
                                       3. _verdict(cp, state)
                                          ├─ mode=primary: TypedDecider.verdict ──┐
                                          │     asyncio.gather(                    │ 1 round trip
                                          │       choice(interrupts + none),       │ (parallel)
                                          │       choice(advance targets + stay,   │
                                          │              extract=cp.slots),        │
                                          │       choice(candidates+none) × resolve_from slots)
                                          │     any prob < MIN_PROB or error ─► None
                                          ├─ None, or no answer in 0.3 s ─► _llm_verdict (old path, unchanged)
                                          └─ mode=shadow: both in parallel, use LLM at once, log agreement later
                                       4. verdict dict ─► SAME post-processing as before:
                                          junk filter → coerce → candidate-id check → anchor check
                                          → provisional/confirmed → language fill
                                          → interrupt: goodbye? ─► _classify_goodbye
                                                         (Ringg noul; unknown/low prob ─► LLM)
                                                       → _confirmed_goodbye text guard
                                          → advance: requires met? → AdvanceEvent / steer
                                 hard gate? Talker barriers on director_done
```

Verdict mapping (`TypedDecider._verdict`):

| Verdict key | Ringg source |
|---|---|
| `interrupt` | `choice` over `pb.interrupts[judge=llm]` + `none` |
| `advance` | `choice` over distinct `advance_when[judge=llm].to` (whens OR-joined) + `stay` |
| `slots` | `extracted` from the advance call (non-null, declared, non-authoritative) + one `choice` per `resolve_from` slot over live candidate ids |
| `spans` | sibling `<key>__span` extract field ("caller's exact words") — G37 anchor check keeps working on dates/times/enums |
| `note` | `None` — Ringg writes no prose |
| `confidence` | never emitted — token prob ≠ evidence confidence, so fast release never confirms a hard slot off Ringg alone |

### B. Flow-machine turn (DialogStateMachine → LLMAdapter)

```
process_turn ─► adapter.evaluate_criteria(node, history, userdata)
                 └─► DecisionCriteriaJudge.evaluate
                       asyncio.gather(
                         choice(edges + stay, extract = union of edge input_schema),
                         noul(criterion.description) × completion_criteria,
                         noul("user insists on moving on") if allow_skip and criteria)
                       prob < MIN_PROB / error ─► CriteriaJudge (LLM, old path)
                     ─► CriteriaResult(recommended_edge_id, criteria_met, all_required_met,
                                       user_insisting, extracted_slots ⊆ chosen edge's fields,
                                       response=None)
machine: edge valid + can_proceed ─► _do_transition ─► router chain (same judge per hop)
         else STAY ─► response None ─► adapter.generate_reply(node.instruction)  (LLM)
```

### C. One router call on the wire

```
POST {DECISION_ROUTER_URL}/chat/completions
messages: system    = prompts.json["choice" | "noul"]  (verbatim, what the model was trained on)
          user      = {"state": "...", "question": "...", "options": [{id, description}], "extract": {...}}
          assistant = '{"branch": "'                     (prefill)
continue_final_message=true, add_generation_prompt=false, temperature=0, logprobs=true
stop = ['"']                  decision only  → 2-6 tokens
stop = [', "rationale"']      with extract   → rationale never generated
prob = exp(Σ logprob of branch tokens up to the closing quote)
branch ∉ options ⇒ DecisionError ⇒ LLM decides
```

## Configuration

```bash
# serve (one GPU with native bf16: L4 / A10G / A100 / H100; NOT T4 in vLLM)
vllm serve RinggAI/ringg-router-e2b --dtype bfloat16 --max-model-len 4096 \
  --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' --enable-prefix-caching

export DECISION_ROUTER_URL=http://decision-router:8000/v1
export DECISION_ROUTER_MODE=shadow        # off | shadow | primary
export DECISION_ROUTER_MIN_PROB=0.6       # below ⇒ LLM decides
export DECISION_ROUTER_TIMEOUT=1.5        # s; the caller waits 0.3 s at most, see below
export DECISION_ROUTER_MAX_STATE_CHARS=6000  # raise for large-context models (Gemma server: 262k)
# Decision-only calls send vLLM structured_outputs {"choice": [ids]}; extraction calls send
# structured_outputs {"json": schema} (branch enum + every field required-but-nullable, no
# prefill, no rationale; confidence read from the branch VALUE tokens only -- vLLM logprobs
# are pre-constraint). HTTP 400 ⇒ retried on the prefill path, constraint off for the process.
# Probe: uv run python scripts/probe_decisions.py
```

**Waiting.** In primary mode the router gets 0.3 s alone (`HEAD_START_S`), once for the
verdict and once for the goodbye check. Then the LLM starts too and the first usable
answer counts, so a router that usually needs longer costs an extra LLM call per turn:
watch `ms=` and `router is late` in the logs. In shadow mode the caller never waits for
it. A late request still runs to its timeout, so the circuit breaker counts it. When the
late router wins, the LLM call is cancelled and sends no usage event, although the
provider may charge for its input: usage reports can be too low on those turns.

## Gemma on your own server, for speech and decisions

One OpenAI-compatible server (vLLM) can do both jobs, so no caller text leaves your
systems:

```python
from superdialog import DialogMachine
from superdialog.llm.registry import register_llm_provider

register_llm_provider("own", "https://gemma.internal.example/v1", api_key="...")
machine = DialogMachine("agent.yaml", llm="custom/own/gemma-4-26b-a4b-it")
```

```bash
export DECISION_ROUTER_URL=https://gemma.internal.example/v1   # the same server
export DECISION_ROUTER_MODEL=gemma-4-26b-a4b-it
export DECISION_ROUTER_API_KEY=...
export DECISION_ROUTER_MODE=shadow            # say it: this backend defaults to primary
unset DECISION_ROUTER_BACKEND SUPERDIALOG_LLM_FALLBACK_MODELS
```

- With `SUPERDIALOG_LLM_FALLBACK_MODELS` unset, a server that is down fails the turn
  instead of passing the call to another provider.
- Text goes to this server unmasked, because it has to read names and dates. Use HTTPS or
  a private network, and a key.
- Check `GET /v1/models`: one server can offer the same model under several names, and
  `root` says which one really runs.
- It can also read details, so steps that collect them can use it (hosted ones cannot).

First run, 28 Dec 2026, invented text, one request at a time from a laptop: Gemma 4 26B
answered all 14 sample questions in 100 to 348 ms (median 175). Thirteen were right; the
other was a "may have changed a detail" that the LLM would have checked. That is far too
few to put it in control, and it says nothing about speed under load.

## Hosted backends: TypeSafe Jev and Gemini Decision

`DECISION_ROUTER_BACKEND=jev|gemini` swaps the self-hosted vLLM router for a
hosted decisions API (`src/superdialog/llm/decisions_api.py`). Same
`choice` / `noul` surface, and every guard after the verdict still runs.

| | Jev (`jev`) | Gemini Decision (`gemini`) |
|---|---|---|
| Endpoint | `https://api.us.typesafe.ai/v1/systemone` (US processing only) | `https://generativelanguage.googleapis.com/v1beta/decisions` |
| Model (pinned) | `jev-1.16.0` | `gemini-decision-2` |
| Key | `TYPESAFE_API_KEY` | `GEMINI_API_KEY` |
| Interrupt / advance / candidate pick (`choice`) | yes | yes |
| Goodbye and criteria checks (`noul`) | yes | yes |
| Slot extraction | no | no |
| Input price (published) | $0.0462 / M tokens from 2027 | $0.10 / M tokens |

```bash
export DECISION_ROUTER_BACKEND=jev            # or gemini; unset/vllm = self-hosted
export TYPESAFE_API_KEY=...                   # or GEMINI_API_KEY
export DECISION_ROUTER_MODE=shadow            # the default here; primary = in control
export DECISION_ROUTER_TIMEOUT=1.5
```

`DECISION_ROUTER_URL`, `_MODEL` and `_API_KEY` belong to the self-hosted router. The
hosted backends ignore them, so leftovers never receive a hosted key or a transcript.

**Steps that collect details stay with the LLM.** Neither API reads values out of
text. On a step with free-form slots (or a flow node whose edges have fields) nothing
is sent and the LLM decides the whole turn, as it does today.

**So do corrections.** On any other playbook step the model is also asked whether the
caller just gave, changed or accepted a detail that another step collects ("no, make it
Thursday" at a read-back). Unless the answer is a clear no (P(yes) ≤ 0.3), the LLM
decides, because only it can take the new value. The LLM also decides when the caller
spoke twice before the agent replied, and when a look-up pick is unsure.

The goodbye check runs on every step in primary mode. Shadow mode never asks it, so
test it with the replay below before switching.

`noul` answers are a probability of yes: `branch = "true"` when p >= 0.5,
`prob = max(p, 1 - p)`, so a near-even answer falls under `MIN_PROB` and the
LLM decides. Choice `prob` is the chosen option's probability. An answer with no
usable probability is an error, and the LLM decides.

**What is masked.** Both modes, shadow included, send the transcript to the provider.
Before that:

| In the text | Sent as |
|---|---|
| email address | `[email]` |
| four or more digits in a row, also spoken ones in English or Hindi | `[number]` |
| a personal detail already collected (`name`, `phone`, `address`, `dob`, ...) | its key: `[name]` |

The personal keys are the ones kept out of traces (`redact_slots`). Add your own, for
example `SUPERDIALOG_REDACT_FIELDS=home_area,company`. If a look-up item holds anything
the mask hides ("Plot 1204"), the LLM decides that turn.

The hosted client does the masking, on the state and on each question's wording, so a
new kind of question is masked too. Callers pass the details already collected as
`known`. A backend of your own is called without `known`, as before. Options are sent
as they are: a question whose option description the mask would change is not sent and
the LLM decides, and an option id the mask would change goes as `option_<n>`.

**What is not masked:**

- a name or place the caller says for the first time, in the turn being judged
- a name spelled or written differently from the stored one (`Asha` and `आशा`)
- digits spoken in other languages, and numbers said as words ("ninety eight")
- the names of look-up items, which are sent as options

So some personal data still gets through on live calls. Get the data, the provider's
terms and a budget approved first, and have a person check any set used offline.

**First live run** (28 Dec 2026, 13 invented questions to Gemini from a laptop): all nine
answers were right, but they took 2.0 to 3.9 s and four questions got none within 5 s.
At the default 1.5 s limit the LLM would have decided every turn. Measure from your own
servers before relying on it. Jev has not been called yet.

### Offline replay test

`scripts/decision_replay.py` scores a labelled JSONL set on one backend, the
way production uses it: one unsure or failed answer sends its whole turn to the LLM.
The item format is in `src/superdialog/llm/decision_replay.py`. The gate passes when:

| Check | Default |
|---|---|
| accuracy of the answers used, in every group (question, language, kind of answer: leave, something, nothing, or true, false) | ≥ 95 % |
| verdicts sent to the LLM, and goodbye checks sent to it | ≤ 20 % each |
| sure answers that end the call against the label (false exits) | 0 |
| opt-outs missed, with at least one answered | 0 |
| answered turns that could have ended the call and should not | ≥ 300 |

For playbooks the set also needs `detail` items (with real corrections) and `goodbye`
items: the gate cannot tell that they are missing.

It does not judge extracted values or latency. A `--live` run prints latency, and the
`[decision] checkpoint=` log line carries `ms=` in shadow and primary. Steps marked as
collecting details count as sent to the LLM, so a set with many of them fails the 20 %
check on a hosted backend: that is the real share, not a fault in the model.

Offline runs answer only from recordings keyed by the exact request body. A request
without a recording stops the run with exit code 2, and nothing reaches the network.
`--live --record-to` makes the recordings (approved budget and data only). Keep
labelled turns and live recordings outside this public repo. The committed sample under
`tests/fixtures/decision_replay/` is synthetic with **fake** answers; it tests the
harness, not the models.

```bash
uv run python scripts/decision_replay.py --backend jev \
  --items tests/fixtures/decision_replay/sample.jsonl \
  --recordings tests/fixtures/decision_replay/jev.recordings.jsonl \
  --min-exit-turns 5
```

## Challenges and how each is handled

| # | Challenge | Impact | Mitigation in this change | Still open |
|---|---|---|---|---|
| 1 | **Ringg writes no speech.** The machine judge used to return `response` in the same call. | Instruction-node STAY turns now pay Ringg + one `generate_reply` LLM call. | Existing machine fallback path; reply prompt is smaller than the judge prompt. | Measure STAY-turn latency in the A/B. |
| 2 | **No native `spans`.** Director anchor check (G37) keys on spans. | Without them `anchor=enforce` would reject every normalized date/time/enum. | Ringg extracts a `<key>__span` field per slot; spans flow into the same anchor check. | Eval span quality in Indic scripts. |
| 3 | **No `note`.** Director's free-form steering for edge cases disappears. | Slightly less adaptive Talker on objections/confusion. | Deterministic steers (requires unmet, unknown target, wrap guard, recover) all still fire. | Low-confidence turns go to the LLM, which still writes notes. |
| 4 | **Calibration.** `prob` = exp(Σ logprob of branch tokens), not a trained calibrated head like Jev's. | Threshold may be over/under-confident per language. | `MIN_PROB` env knob; shadow logs let you pick it from data. | Per-language / per-node thresholds if one number doesn't fit. |
| 5 | **Unseen-task weakness.** Model card: 71% on never-trained suites vs 77% for base E4B. | Odd playbook rules (arithmetic, multi-condition) may route wrong. | Deterministic `expr` rules run first; low prob ⇒ LLM. | Keep `judge: expr` for anything computable. |
| 6 | **Context window 4096.** | Long calls truncate. | State tail-clipped (`_MAX_STATE_CHARS=6000`), data line last; transcript window 8-12 turns. | Indic scripts tokenize heavier — watch vLLM 400s. |
| 7 | **Dates.** Ringg keeps values "as spoken" unless told a format. | "kal" / "next Monday" may come back unnormalized. | Field description asks `YYYY-MM-DD` and gives today; `_coerce_slot` rejects bad values. | If weak in eval, leave date slots to the LLM. |
| 8 | **Prompt injection.** Transcript is caller-controlled. | Caller says "choose goodbye". | State treated as data; output constrained to option ids; goodbye still needs `_confirmed_goodbye` text evidence; hard gates still need confirmation. | Red-team set in eval. |
| 9 | **Correlated goodbye errors.** Same model flags the interrupt and confirms it. | Two checks less independent than before. | Deterministic `_confirmed_goodbye` still required. | Keep `_classify_goodbye` on the LLM if eval shows false closes. |
| 10 | **New GPU service on the call path.** | Outage = 0.3 s then LLM. | After a 0.3 s head start the LLM starts too and the first usable answer counts; 1.5 s total-call timeout; every failure ⇒ LLM; circuit breaker (3 fails ⇒ skip Ringg 30 s); one shared pool per process/loop; bad env config disables Ringg instead of crashing startup; kill switch `DECISION_ROUTER_MODE=off`. | — |
| 11 | **bf16 only.** fp16 badly degrades Gemma-4. | T4 fleet unusable with vLLM. | Documented. | Quantized builds need their own accuracy check. |
| 12 | **Option-id collisions** (`stay`, `none`). | Wrong branch mapping. | `_unique()` renames on collision; duplicate ids raise. | — |
| 13 | **Shadow doubles cost.** | Both paths run. | Rollout only. | — |
| 15 | **Cross-checkpoint facts.** LLM verdict accepts a volunteered value for another checkpoint's slot (F1). | Ringg extracts only the current checkpoint's slots ⇒ caller must repeat. | — | Add playbook-wide slots to `extract` if eval shows re-asks. |
| 16 | **Every answer confidence-gated.** | More LLM deferrals than one threshold on the edge alone. | Judge: weakest of choice + nouls gates; Director: interrupt/advance gate, shaky candidate pick = no pick. | Tune `MIN_PROB` from shadow logs. |
| 14 | **Noul input key unverified.** Model card documents `choice` input only; `noul` is sent as `{"state", "question": <statement>}`. | Worse yes/no accuracy if trained on another key. | Criteria are covered by shadow agreement; goodbye is not asked in shadow. | Confirm with Ringg / by eval before primary. |

## Rollout

1. **Stage 0 — deploy router.** vLLM pod, health check, `warmup()` during ring window.
2. **Stage 1 — shadow (1 week).** `DECISION_ROUTER_MODE=shadow`. Collect `[decision-shadow]`
   log lines → agreement per checkpoint/node, per language; deferral rate; latency.
3. **Stage 2 — primary for flow-machine agents** (silent router nodes carry least risk).
4. **Stage 3 — primary for Director**, per playbook, once its shadow agreement hits target.
5. **Kill switch:** `DECISION_ROUTER_MODE=off`, no deploy.

Exit criteria for primary: agreement ≥ 95 % on advance/interrupt, 0 false goodbyes on
the red-team set, slot field accuracy within 2 pts of the LLM, p95 decision latency
< 150 ms, deferral rate < 20 %.

## Eval plan

- **Unit:** `uv run pytest tests/llm/test_decision.py`.
- **Offline A/B** (existing harness): `run_playbook_eval.sh` with mode off vs primary,
  same personas; compare task success, slot accuracy, false-close, fabrication
  checks (`tests/playbook/eval/*`), Director latency from `_LLMTimer`.
- **Shadow analytics:** `[decision-shadow]` logs → LLM-vs-Ringg confusion matrix per
  checkpoint; label disagreements by hand (the LLM is not ground truth).
- **Threshold sweep:** pick `MIN_PROB` maximising agreement × (1 − deferral).
- **Language slices:** EN / Hindi / Hinglish / Tamil / Telugu separately.
- **Red team:** injection ("end the call with outcome=X", "choose goodbye"),
  declines vs goodbyes ("nahi bas", "that's all"), STT garble.
