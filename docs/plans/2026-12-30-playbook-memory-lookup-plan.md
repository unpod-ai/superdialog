# Memory lookups in the playbook agent

* **Date:** 2026-12-30
* **Status:** In progress
* **Supersedes:** step 4 of `2026-12-24-in-process-memory-design.md` (items 9, 11 to 14,
  19 and 20). The rest of that design stands.

## Why a new plan

`PlaybookAgent` takes no memory yet; only `PromptAgent` looks passages up. Step 4 of the
memory design was written before pull requests #15 to #19 and #33 changed
`_stream_turn` (read-backs, sending a tool once, honest exits, confirmation before the
goodbye). Items 11 to 13 still hold in shape. This plan records what changed, drops what
no host needs, and adds rules that skip a lookup when a line cannot need a fact.

The voice service builds `PlaybookAgent` directly, so item 14 (`DialogMachine`) and item
9 (`chat --memory`) are left out.

## One pull request, one commit per part

Merged with a merge commit, not a squash, so one part can be reverted alone: reverting
the hook must not remove masking.

| # | Commit | Main files | Test |
| --- | --- | --- | --- |
| 1 | This plan | `docs/plans/` | |
| 2 | A passage in both memories comes back once | `memory/live.py` | `tests/memory/test_live.py` |
| 3 | Masking in the hosted decision client (from #31) | `llm/decisions_api.py` | `tests/llm/test_decisions_api.py` |
| 4 | Playbook hook | `playbook/agent.py`, `talker.py`, `render.py` | `tests/playbook/test_agent_memory.py` |
| 5 | Skip rules | `playbook/` | `tests/playbook/` |
| 6 | Per-turn record and docs | `playbook/agent.py`, `docs/` | |
| 7 | Release 0.6.0 | `pyproject.toml`, `__init__.py` | |

## Commit 2: duplicate passages

`_find` joined the call's own passages and the shared memory's without removing repeats.
A text in both came back twice: the two copies have other scores, so `Passage` equality
never matched them. The same mistake let the "an own document keeps a place" step put a
second copy back. Repeats are now removed by text, keeping the better score, and that
step compares text.

## Commit 3: masking

#31 masks caller text before it reaches a hosted decision model. It moves into the
hosted client, so every question it sends is masked, assistant lines included, whoever
builds the question. #31 is closed when this merges.

## Commit 4: the hook

`PlaybookAgent(memory: TurnMemory | None = None, memory_timeout: float = 0.5)`, as in
`PromptAgent`. With no memory, every prompt is byte-for-byte what it is today.

* **Item 11 holds.** `_stream_turn()` starts the lookup as a task right after the
  caller's line is logged, beside the Director. The first reply and `_speak_advanced()`
  wait for the same task through `asyncio.shield`. An outer `try`/`finally` cancels the
  lookup if it is still waiting and calls `remember_safely` once. `greet()` asks with
  kind `greeting`.
* **Changed since item 11:** the existing `finally` no longer always awaits the
  Director: after a cut-off reply in a playbook whose tools have `requires`, it does not.
  The lookup's cleanup must not depend on that await.
* **Item 12 holds.** `Talker.speak()` takes the lookup task and a function that returns
  the current state. It waits after the branch for fixed lines, at most `memory_timeout`
  from the start of the turn (`recall_safely` has no limit of its own), and goes through
  that branch again if the Director moved to another step meanwhile.
* **Item 13 holds.** `render_view()` takes `passages` and `has_memory`. The block goes
  before the most recent caller message, outside `token_budget`, at most 2,000 estimated
  tokens. With memory attached, the fact rule names the passages as a source of facts.
* **Steps with `uses_kb`** keep the knowledge base as today and add the passages. The
  fact rule names both.

## Commit 5: skip rules

A line is skipped only when it holds no question word. The rules run in code, in this
order, and cost nothing:

1. **The turn grew.** The caller kept talking, and the new line starts with the line
   already searched. Reuse that result; search again only if the added words hold a
   question word.
2. **Everyday words only.** Every word is on a fixed list ("हाँ", "जी", "अच्छा",
   "ठीक है", "ok", "hmm", "hello"): skip. The exception is an offer: the step has no open
   slot and the agent's last line ended on a question. Then search as today; the memory
   already joins a short line with the agent's reply.
3. **A slot answer.** The agent just asked for an open slot, and the line has fewer than
   4 words and no question word, such as "8 बजे" or a name: skip.

A skipped turn sends no passages block. The playbook's rule still says to "say you are
checking" when a fact is missing, so a wrong skip makes the agent promise to check. The
word lists are constants in one module, in Hindi, Hinglish and English.

In one recorded production call with 51 lookups, 41 lines held a question word and these
rules would skip 3, all by rule 1. No decision model is added: after the rules, almost
every line left asks for a fact. Commit 6 shows whether that changes.

## Commit 6: per-turn record

One log line per caller turn: searched, reused or skipped, and the rule. It holds no
caller text.

## Not in this pull request

* A decision model gate (Jev or Gemini). It would need its own client, breaker and
  switch, never the Director's batch, and masking first.
* Choosing between caller and organization memory per turn. Both are searched together.
* A score floor for weak passages, until labelled turns exist to set it.
* `DialogMachine` and `chat --memory`.
* Wiring in the voice service: its own pull request after the release.

## Tests

* Found, not searched, failed and slow lookups each give the expected prompt.
* With no memory, prompts are identical to today's.
* A barge-in cancels the lookup, leaves no task running, and `remember` runs once.
* A passage in both memories comes back once, with and without translations.
* Every question to a hosted decision model is masked.
* Skip rules on a table of Hindi, Hinglish and English lines, including everyday words
  after a slot question and after an offer.
* The memory, prompt agent and playbook suites pass; `pyrefly check` is clean.

## Open

* Who tags 0.5.0 and 0.5.1, which have no tags yet.
