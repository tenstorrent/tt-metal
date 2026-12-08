# Task 1488: Flash dense, matmul block-table floor per Flash cell

Base: 297e7379abb5 (Flash land head, task 1456's commits; never edit them). Floor source: 205e5558cda9 +
968d82851319 on branch ttp/t1474-... (never 2038227a9102). No push before
`git cat-file -e origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py` passes.

## Candidate cells (from 1474: /home/smarton/fasth3/private/flash/timings/GAP-port-1474.txt)

| cell | rung as served (tiles a core) | floor off -> on, s a call | needs a ladder rung | note |
|---|---|---|---|---|
| 10 s first + last | 82688 (27) | 16.45 -> 15.15 | yes: 77824 (26, trapped) | rung alone -0.3 s; other noise length, so another clip than as served |
| 15 s text | 111616 (37, trapped) | 28.08 -> 26.63 | no | same rung and trace as 15 s first keyframe |
| 15 s first keyframe | 111616 (37) | 28.43 -> 27.48 | no | same rung as 15 s text |
| 5 s first keyframe | 41984 (14/17/17, trapped) | 6.28 -> 6.02 | no | |
| 15 s first + last | 120320 (40) | not run, estimate -1.6 | yes: 113664 (37) | D 29.63 |
| 5 s text, 5 s first + last, 10 s text, 10 s first keyframe | | no gain | | out |

The block size is baked into the trace of a ladder rung, so an entry is (Flash, rung). Rung 111616 carries two cells.

## Design

- agmm_config: the floor from 205e5558cda9 (naming of 968d82851319), reached by an argument, not the env.
- Flash pipeline: own table of rungs with the floor on; off key gives the base byte for byte.
- 10 s first + last: Flash-only ladder with rung 77824 (covers `__init__` and `adopt`/`release`).

## State

- 00:25 PST 12-08: read done, nothing rendered or opened, no code yet.
- Next: rule addendum /home/smarton/fasth3/private/flash/RULE-port-add-1488.txt (+ .sha256) before any new clip;
  then the 10 s first + last commit, its CPU tests, the blx04 job.

## 00:28 PST 12-08 (after compaction 3)
Done: cell list noted; rig of 1474 read (tt-project/t1474/run1474.sh, drive_flash1474.py, chain1474.sh; a job = one
model load + a plan of clips; tree copy of the commit laid over tt-project/worktrees/t1442-build).
Design fixed: `agmm_block_size(k, n, m, floor=False)`; `agmm_kwargs(..., floor_rows=())`; kwarg from pipeline
`_build_transformer` -> transformer -> block -> attention; Flash overrides a base method that returns () with its
table of rungs (rows per device = rung // sp_factor); off key MINIMAX_H3_AGMM_TABLE_FLOOR=0; Flash-only ladder
adds rung 77824 (10 s first + last pads there instead of 82688), also on adopt/release.
Next, in order: (1) rule addendum /home/smarton/fasth3/private/flash/RULE-port-add-1488.txt (+ .sha256, 444),
(2) code + CPU tests for 10 s first + last, tests run on the base too, (3) rig in tt-project/t1488/ (tp-commit),
CPU collect proof, device-lint, chain under ttp detach, hand off waiting.

## State 00:42 PST 12-08 (run 5521, after the coordinator's 00:27 update)
- Rule addendum written 00:29 PST before any clip: /home/smarton/fasth3/private/flash/RULE-port-add-1488.txt
  (sha256 f6f52c1e...e99952). On 1474's rows only 10 s first + last (rung 77824) passes; 5 s first kf misses pulse,
  15 s first kf misses flicker (rung 111616 stays off); 15 s first + last (113664) has no rows.
- Branch: cherry-picks f0f2d48955fe (of 205e5558cda9) and c7938e213166 (of 968d82851319) on 297e7379abb5.
- c3 (in work, uncommitted): floor by rows argument, not env: agmm_block_size(..., floor=), agmm_kwargs(...,
  table_floor_rows), param agmm_table_floor_rows through attention / block / transformer, pipeline hook
  _table_floor_rungs() (base: none; Flash: FLASH_TABLE_FLOOR_RUNGS[(task, TP, SP)], off with
  MINIMAX_H3_AGMM_TABLE_FLOOR=0). Tests to adapt: tests/unit/test_minimax_h3_agmm_pins.py (floor=True), add Flash
  tests in tests/models/minimax_h3/test_flash_minimax_h3.py.
- c4 (not written): Flash's ladder gets rung 77824 (base helper _ladder_with_floor_rungs at ladder set-up; adopt /
  release keep bucket_ladder). This switches the 10 s first + last cell on.
- Served path for Flash (1474 arm D): MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1, bucketed, 4x8 preset ladder.
- 10 s first + last figures: 16.81 = clip with text encode as served (82688); 16.45 = call as served; 16.15 = call
  at rung 77824 floor off; 15.15 = call floor on (15.48 with encode; author 15.22).
- Next: tests, commit c3, c4, rig in tt-project/t1488/ (copy of 1474's run/drive/chain, own blx04-submit.sh),
  device-lint, chain under ttp detach; push waits on the Flash port reaching origin/ltx-rt.
