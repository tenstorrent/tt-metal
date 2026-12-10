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

## 19:58 EST: refined step 2 design (4th compaction; nothing on a box yet, 0 of 3 jobs)
- Tip to stage: 54bc1bd94258 (task 1680; coordinator update of 19:55 EST: stage this tip). Box yyz2-d30u08.
- yyz2-c31u02 is paused for FastH3 until Quad writes it is back (Quad's note 07807f53396ffa4a): no CPU job there.
- Arm `walk` (job 1): the real warm-up unchanged (create_pipeline(..., task="ref2va", warmup=True, HyperFlow
  adapter, shifts 12/3), MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_DRAM_PROBE=1), with logging-only class wrappers
  set before create_pipeline: `_run_forced_fit` (a row per call in rungs.jsonl: rung, bound / skipped (None) /
  error, seconds, num_frames, DRAM view per bank) and `_warm_denoise_buckets` (a row when the walk returns or raises).
  The walk binds largest first; a rung whose shortest request does not fit is skipped (`None` -> continue), so
  "18 bound" is counted from the rows, not assumed. An OOM raises out of the walk: arm.json names the rung.
- Estimated walk (design only, from task 1667's records): 2 forwards x 2,281,728 rows x 6.6e-5 s = about 300 s of
  forwards plus 18 calls' overhead and a 40-90 s load: likely over one 540 s window cold. Stopped on time -> exit 7.
- Arm `tables` (job 2 if the walk does not finish): `_before_step` raises a private exception at step 0, so each
  rung's tables bind without forwards, all 18 in one process, free memory after each; then real forced runs
  (2 forwards) on 326,656 and 212,992 with all 18 bound. Measured: tables of 18 rungs + the two largest transients
  in one process. Computed: the forwards of the other 16 rungs (each smaller than a measured one).
- Step 3 (a clip on the top rung after the warm-up) does not fit a 570 s job after a walk (computed); the walk's
  first forced run is a ref2va generation on the top rung with the full request, the measured stand-in.
- Next: write job1679.sh, drive1679.py, stage1679.sh, chain1679.sh in tt-project/t1679/; py_compile, bash -n,
  killscan; read-only box checks; ledger entry; `ttp detach t1679-chain`; hand off waiting.

## 20:05 EST decisions (after the 5th compaction)
- 19:55 EST update acked: stage tip 54bc1bd94258 (task 1680 above 12dafb55e498 above 4ffa7ad671bf); yyz2-c31u02 paused, chain uses no CPU host.
- Arm `walk`: the tree's warm-up unchanged (create_pipeline warmup=True), logging wrappers on `_run_forced_fit` (one row per
  rung in rungs.jsonl: rung, bound/skipped/error, seconds, DRAM view) and `_warm_denoise_buckets` (arm.json + done when the
  walk ends or a rung raises). Stop on time -> `stopped`, exit 7.
- Arm `tables` (only if walk-1 stops on time): phase 1 binds each rung's tables largest-first and aborts at step 0
  (`_before_step` hook), one row per rung with free memory; phase 2 is the real walk with all tables bound; `done` once
  phase 1 is whole and the forced runs of 326,656 and 212,992 passed.
- Chain order, at most 3 started jobs: walk-1; rc 7 -> tables-1; rc 7 -> tables-2 (or walk-2 when tables is done).
- Step 3: a top-rung clip after a full walk does not fit a 570 s job; stand-in = the walk's first forced run (top rung).
- Next: write job1679.sh, drive1679.py, stage1679.sh, chain1679.sh here; py_compile, bash -n, killscan; read-only box checks;
  ledger entry; `ttp detach t1679-chain`; hand off waiting.

## 20:10 EST state (6th compaction)
- job1679.sh written (sed of job1667.sh; arms `walk|tables`; MINIMAX_H3_DRAM_PROBE=1 added; rungs.jsonl in the collect list). Header comment still names the old arms: fix.
- Update 20:07 EST (sulphur's reply a2eebb6a32881fce): the verdict note is what lets them roll; on a pass name the checked commit, on a fail say the rung commit must not be rolled. They lack a free-device-memory number after a complete warm-up: write free memory beside each rung's row and after the last rung, and put it in the note to sulphur.
- tables arm `done` = phase 1 whole (every rung's tables bound or skipped, free memory after each) AND the top rung's forced run passed in phase 2. walk arm `done` = the tree's walk returned.
- Chain (at most 3 started jobs): walk; walk again if the first only built a leaf; else tables; else walk. rc 0 or 7 or 255 -> next turn; other -> stop with log lines.
- Next: write drive1679.py (from drive1667.py lines 21-233 + new wrappers), stage1679.sh, chain1679.sh; py_compile, bash -n, killscan; read-only box checks; ledger entry; `ttp detach t1679-chain`; `ttp obligation progress o569`; hand off waiting.

## 20:17 EST state (7th compaction)
- drive1679.py written (588 lines, py_compile OK, last line `# READY1679`): arms `walk` (the tree's own walk, one row
  a rung) and `tables` (phase 1: every rung's tables bound, forced run ended before its first forward by `_TablesBound`
  from `_before_step`; phase 2: the tree's own walk with all tables resident). Rows in `rungs.jsonl`, summary `arm.json`,
  `done` holds the verdict line. Free DRAM (MB a bank) beside each row.
- Left: fix job1679.sh header comment; stage1679.sh; chain1679.sh; bash -n + killscan; read-only box checks; ledger
  entry; `ttp detach t1679-chain`; `ttp obligation progress o569`; hand off waiting.
- 0 of 3 device jobs used; nothing written to any box yet.

## 20:24 EST state: chain launched, hand-off waiting (run 6451, 8th compaction)
- Scripts (commit a2fee93983b7 on fasth3-opt): drive1679.py (arms tables, up, walk), job1679.sh, stage1679.sh, chain1679.sh.
- Chain: `ttp detach t1679-chain` (pid 1441489), log and rc in tt-project/state/runs/6451/t1679-chain.{log,rc};
  state /home/smarton/fasth3/data/t1679/chain/state; results come to /home/smarton/fasth3/data/t1679/out/<arm>/
  {arm.json,rungs.jsonl,setup.jsonl,done,stopped,log-lines.txt}; job logs' lines in chain/<tag>.log.
- Commit staged by the chain: ltx-rt tip 54bc1bd94258 (Python tree on build a29b7b89691c; `git diff --quiet a29b7b89691c 54bc1bd94258 -- ttnn tt_metal` rc 0).
- Box yyz2-d30u08: at launch its lock was held by FastH3 task 1673 (since 20:22 EST); the chain waits (stage step first, under the lock).
- Order of jobs (at most 3): tables (every rung's tables bound, free DRAM after each, then the tree's walk from the top with all
  tables resident, until 570 s), up (tables again, then forced generations of the rungs left, smallest first), walk (the tree's own walk).
  The chain stops early when a done file says `failed: true`.
- Ledger entry 8795 (files in the lane folder; undo in the entry). o569 progress sent. 0 of 3 device jobs used at hand-off.
- Next run (step 4): read chain log's last line (CHAIN1679 DONE/FAILED), out/tables/arm.json and out/up/arm.json (rows per rung:
  result, seconds, mem.free_mb a bank), then: verdict; serve line (backup .bak-1209s; on a pass `serve: 54bc1bd94258...` with a comment
  naming the commit the jobs ran and that 12dafb55e498 is comment-only and 54bc1bd94258 a CPU-side cut), fasth3-serve-stale; note to
  sulphur with rows and free-memory readings (answering a2eebb6a32881fce); `ttp note "FIRST: ..."`; Proposal follow-up if a rung fails;
  `ttp obligation receipt o569`; result.json with cells warmup-18 and serve-line and the chat message. Cost sum of the earlier tasks: $105.18.
- Say plainly: measured = tables of all rungs resident at once with free DRAM after each, plus forced generations per rung (across
  jobs, each with all tables resident); not measured unless reached = trace capture, VAE and prompt warm, low-res default requests,
  one uninterrupted warm-up (it does not fit a 570 s job).

## 21:35 EST 12-09: verdict (run 6473): pass, 18 of 18 rungs bound; steps 2 and 4 done, step 3 not run (no job left)

Verdict: the bucketed ref2va warm-up walk (MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_DRAM_PROBE=1, every other key unset)
bound 18 of 18 rungs with no 'Out of Memory' on 4x8 box yyz2-d30u08 at ltx-rt 54bc1bd94258 (holds 4ffa7ad671bf).

Jobs (3 of 3 used, each at most 570 s under the box's lock; chain log `state/runs/6451/t1679-chain.log`):
- `tables-1` 20:26-20:35 EST rc 0: every rung's tables bound without forwards (free MiB a bank 1035.2 down to 998.1), then the
  tree's own walk with all 18 tables resident: 18 of 18 bound (free 924.9 down to 897.2 MiB a bank).
  Tree's probe at the top rung 326656 with all tables resident, after step 1: allocated 30.889 of 34.179 GB a device, free
  3.290 GB, largest free block 211.4 MB a bank (the tightest reading of the task).
- `up-2` 21:15-21:17 EST rc 0: the 18 tables bound again, same free readings; nothing left to force.
- `walk-3` 21:17-21:26 EST rc 0: the tree's own warm-up untouched. Walk 21:18-21:22 EST: 18 of 18 bound, `first_error` null.
  Then `_warm_vae_decode` ok; the job's deadline stopped it during the stage after that (audio decoder warm).

walk-3 rows (rung, frames, free MiB a bank after, largest free block MiB a bank); before the
walk free 1186.9:

| rung | frames | free | largest |
|---|---|---|---|
| 326656 | 362 | 964.6 | 860.7 |
| 283136 | 124 | 948.9 | 860.0 |
| 240640 | 243 | 930.6 | 859.3 |
| 212992 | 124 | 925.7 | 859.0 |
| 204544 | | 921.2 | 858.9 |
| 173824 | | 917.4 | 858.9 |
| 147712 | | 914.2 | 858.8 |
| 125440 | | 911.5 | 858.8 |
| 106496 | | 909.1 | 858.7 |
| 90368 | | 907.2 | 858.6 |
| 76800 | | 905.5 | 858.6 |
| 65280 | | 904.1 | 858.5 |
| 55296 | | 902.8 | 858.4 |
| 46848 | | 901.8 | 858.4 |
| 39680 | | 900.8 | 858.3 |
| 33536 | 62 | 899.2 | 858.2 |
| 28416 | 62 | 898.6 | 858.2 |
| 24064 | 31 | 897.2 | 858.1 |

Tree's probe (device 0) in walk-3, after step 1 of a rung: 326656 free 3.623 GB, largest free block 272.2 MB a bank; 283136 3.710 GB,
292.5; 240640 3.882 GB, 346.2; 212992 3.923 GB, 369.5. After the last rung: allocated 26.653 of 34.179 GB, free 7.526 GB, largest
free block 899.7 MB a bank. After the video decoder warm: 894.3 MiB a bank free.
Kept memory: rung 212992 about 4.9 MiB a bank (39 MiB a device); the 17 rungs under the top one 67.4 MiB a bank together.
The seconds are the log rows the spec asked for, not a timing claim (no warm-cache control, host load 19-21).

Measured: the walk in two processes, the 18 tables resident at once in three, the video decoder warm after the walk.
Not measured: the warm-up stages after the video decoder warm (audio decoder, prompt encoder, trace capture, low-res default
requests; the tree's comment calls the walk the only stage that can run out of device memory); a full 8-forward clip on the top rung
after the warm-up (step 3: no job left; the tables-1 probe stands in); the peak inside a forward (the probe reads after a step).
Computed: nothing for the 18-rung question.

Step 4 done:
- Serve file line 1: `serve: 54bc1bd94258eb5f3bda1743713deeef9eb05f98` since 21:35 EST (backup `.bak-1209s` holds the f45ee407c95d
  line); `fasth3-serve-stale` printed nothing, rc 0.
- Note to sulphur: a82cb610453cc391 (verdict, checked commit, rows, free memory, what was not measured, the question about its own
  ladder). Earlier: af230a45bfb3c8bd (step 0), answered by a2eebb6a32881fce.
- `ttp note "FIRST: ..."` posted about 21:34 EST.
- Ledger entry 8795 (this task's files in the lane folder on yyz2-d30u08): the box's lock was held by another project's job from
  21:29 EST, so the removal runs detached under the lock (`state/runs/6473/t1679-cleanup.{log,rc}`, script `cleanup1679.sh` there)
  and closes the entry itself; if it fails the entry stays open with its undo command and ends 2026-12-12 20:23 EST.

Open question sent to sulphur: its worker logs on the project host show a ladder line of its own ('68 rungs (51 added, every 2048
rows up to 131072)') and 'h3_warm skipped=kernel_cache_complete'; our rows hold for the tree's 18-rung ladder with nothing else resident.
- 21:39 EST: time labels corrected (this section was written at 21:35 EST, not 21:45; the serve line was set at 21:31 EST and its label now says so, the sha unchanged). The clean-up of ledger entry 8795 still waits on the yyz2-d30u08 lock (another project holds it since 21:29 EST); it closes the entry itself.
- 21:39 EST: the seconds column is out of the rows table and the decoder-warm seconds out of the job line (the spec orders no timing table); the raw rows log keeps them.
