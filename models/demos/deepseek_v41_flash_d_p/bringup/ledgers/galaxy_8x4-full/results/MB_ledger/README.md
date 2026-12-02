# model_bringup's MB.* ledger evidence (read-only archive)

What it is: the evidence of the MB.* tasks (MB.1 .. MB.P9x, 2026-11-21 .. 2026-12-01) that ran on the old
`dnijemcevic/model_bringup` branch (the single-request 5120 line) before it was reset to this branch
(`dnijemcevic/model_bringup_batching`; owner 2026-12-02, CV.1 section 4, carried over by CO.1). Copied verbatim; nothing
here is read by the orchestrator, the gate or the model. The live ledger (tasks.yaml, state.chunks, results/) does not
contain these tasks.

Backup ref: `dnijemcevic/model_bringup_backup_20261202` = `0b09a80c16f` (the old model_bringup head; every file here is
`git show 0b09a80c16f:models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/<path>`). Code these
results measured lives in that ref's history; this branch carries the same single-request computation since P1.2.

| File | What |
|---|---|
| `MB.*.json`, `MB.*_*.md` | the MB tasks' gate results and reports, as model_bringup's `results/` had them |
| `knowledge_use/MB.*.json` | the MB attempts' knowledge-use reports |
| `ladder_5120_20261121.md` | MB.3's 5120 performance ladder at real fixed histories (the method the CV.1 ladder repeats) |
| `tasks_MB.yaml` | the 20 MB.* task entries of model_bringup's `tasks.yaml`, verbatim (titles, details, gates) |
| `state_MB.json` | the MB.* keys of model_bringup's `state.chunks` (`state`), `history_state.chunks` (`history_state`) and `state_metrics.chunks` (`state_metrics`) |

Some reports the MB tasks name (MB.1_fresh_walls.md, MB.4_slowdown.md, MB.5_no_conversion.md, MB.6_ladder.md,
MB.7_threshold.md) were never committed on model_bringup (`git log` of the backup ref has no version of them); their
numbers are in the matching `MB.*.json` and in model_bringup's BREADCRUMBS.md at the backup ref.

Current numbers for the 5120 single request: results/CV.1_report.md (CV.1, which re-measured the full 5120 ladder on
this branch against MB.P9).
