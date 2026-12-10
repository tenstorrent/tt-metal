# Task 1679: H3 ref2va 4x8, does the bucketed warm-up bind all 18 rungs? (no_push)

Times are EST (America/Toronto). Run dir of the first run: tt-project/state/runs/6451.

## Step 0, done 19:40 EST 12-09
- Serve file /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt line 1 set back to
  f45ee407c95dc6400ca714e15b36277108b3f2db (backup .bak-1209r; undo = copy it back). fasth3-serve-stale clean.
- Note to sulphur: af230a45bfb3c8bd (filed local).
- Next backup name for step 4: .bak-1209s.

## Step 1, records (no device)
- Cost of the chain: task 1664 $13.99 + task 1665 $8.41 + task 1667 $82.78 = $105.18.
- Ladder MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8 after 4ffa7ad671bf, 18 rungs: 24064, 28416, 33536, 39680, 46848, 55296,
  65280, 76800, 90368, 106496, 125440, 147712, 173824, 204544, 212992 (new), 240640, 283136, 326656.
  Sum 2,281,728 rows.
- `_warm_denoise_buckets` (pipeline_minimax_h3.py): walks `sorted(self.bucket_ladder, reverse=True)`; each rung not yet
  warm runs `_run_forced_fit(rung, prompt, request, shrink=...)` = one whole forced generation with 2 forwards (3 with a
  Sol schedule). An allocator 'Out of Memory' is raised there: the warm-up ends at the first rung that does not fit.
- What a bound rung keeps on the devices (`_BucketState`, bound once): rope_cos, rope_sin, adaln row indices,
  adaln_tile_map, adaln_expanded, tsi, assembly_idx, vsa_prepass. All sized by the rung's rows; no denoise traces on
  4x8 (trace_denoise is quad-only).
- No log on record shows the tree's own bucketed ref2va warm-up running on a device: tasks 1664, 1665, 1667 ran with
  warmup=False; serving's worker logs on blx04 (12-04..12-09) print `PERF|load|h3_warm skipped=kernel_cache_complete`
  on 81 starts and a ladder of serving's own ("68 rungs (51 added, every 2048 rows up to 131072)").
  So no seconds per rung and no free memory after 17 rungs exists on record. Nearest: after serving's warm on an r2v
  worker alloc_mb 11235, free_mb 20720; per job largest_free 2220 MB, floor 2055 MB; bank 4,188,455,296 B, 8 banks.
- Sulphur's answer to task 1667's landing note (8bcbc07ffc11c3ea, by the coordinator's update 19:42 EST): ltx-server
  keeps no warm list keyed by rows; the tree's own warm-up walks the ladder. (Against the worker log lines above: a
  context gap for the hand-off.)
- Time for the design, from task 1667's records only (no new timing): a step about 6.7e-5 s per row (14.09 s at
  212,992, 16.7 s at 240,640, about 22 s at 326,656); other parts of a full-reference call 27-30 s warm; pipeline
  load 40-90 s. 18 rungs x 2 forwards is about 590 s warm: it does not fit one 570 s job.

## Step 2, design
- Box: yyz2-d30u08 (lock `yyz2-d30u08`, folder /mnt/raid/smarton/fasth3-d30u08): transformer_ref, the HyperFlow leaf,
  build a29b7b89691c and task 1667's tree exist only there. At 19:50 EST its lock was held by Quad task 15554.
- Commit: ltx-rt tip at 19:52 EST = 54bc1bd94258eb5f3bda1743713deeef9eb05f98 (task 1680), above 12dafb55e498 (task
  1676), 4ffa7ad671bf (task 1667), f45ee407c95d. `git diff --quiet a29b7b89691c origin/ltx-rt -- ttnn tt_metal` rc 0:
  the compiled parts equal build a29b7b89691c.
- Driver drive1679.py: `create_pipeline(..., warmup=True)`, MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_DRAM_PROBE=1,
  a logging-only wrapper on `_run_forced_fit` that appends one fsynced JSONL row per rung (rung, bound or error,
  seconds, DRAM free/allocated/largest per bank). Stop path copied from drive1667.py. Then the top-rung clip (step 3)
  if time is left.
- If one job does not reach all 18: measured = the largest rungs bound in one process with free memory after each;
  computed = the smaller rungs' persistent need from the per-row fit of the measured deltas. Say which is which.
- At most 3 device jobs, each <= 570 s, never 1200.

## State
- 19:52 EST: no file of this task on any box, 0 of 3 device jobs used.
- Next: write job1679.sh (job1667.sh, names changed, probe env), drive1679.py, stage1679.sh, chain1679.sh; killscan;
  read-only box checks; ledger entry; `ttp detach t1679-chain`; hand off waiting.
