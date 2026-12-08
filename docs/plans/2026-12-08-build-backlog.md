# Build backlog (from the 2026-12-08 playbook / VoiceEnv review)

Stable branch: `superdialog-main`. Each item: own branch from `superdialog-main`,
build + test, PR back into `superdialog-main`.

| # | Item | Repo | Size | Depends on | Design |
|---|---|---|---|---|---|
| 1 | Dependency index on `Playbook` (reads/writes/produces/consumes per checkpoint) | superdialog | S | — | revisit §1 |
| 2 | Hard-slot correction fix (re-confirm instead of silent drop) | superdialog | S | — | revisit §2 |
| 3 | AgentManifest + introspector + static findings (`eval inspect`) | superdialog | M | 1 | introspector §1–2 |
| 4 | Coverage compiler + scenario generator (`eval generate`) | superdialog | M | 3 | introspector §3–5 |
| 5 | Coverage report from run events (`eval coverage`) | superdialog | S | 3 | introspector §6 |
| 6 | Revisit: dependency-aware backtracking + replay | superdialog | L | 1, 2 | revisit §2–4 |
| 7 | Embedded calls hang up on terminal checkpoint | supervoice | S | — | (bug) |
| 8 | Wire VoiceMem memory into phone paths | supervoice | M | — | (bug) |
| 9 | Doc drift: gate default, `split_utterance`, linear-only prompts | both | S | — | — |
| 10 | Fix sunrise example: fallback steps chained onto happy path | supervoice | S | 3 (detects it) | — |

Suggested order: **1 → 2 → 3 → (4, 5, 6 in parallel)**; 7 independently.
