# t769 notes (10Eros-Max non-attention matmuls; batch member #774 below)

## Where it stands (2026-11-27 01:55 PST)

Branch `ttp/t769-10eros-max-non-attention-matmuls-user-97`, base origin/ltx-rt `b6a4576a6e21` (also the build).
Code commits: `6416a68287ed` stage 1 pins (provisional) + tests, `4b78db4b90bf` stage 2 flags + test,
`5664d0bbdea5` pin override sixth field, `7c2275e0acbe` `MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS` (plan #775's rail),
`fbdc36cd1a9f` #774's step cache (host code + 17 tests), `b113066194dd` the swept BH BALANCED pins (stage 1's
delivery commit: pruned 10Eros on Blackhole already defaults to BALANCED, `MINIMAX_H3_AGMM_MODE=accurate` restores
today's table). All Python only. origin/ltx-rt has moved to `f5a3c0431f34` (compiled sources differ): the branch
stays on its base for the A/B (both arms on one tree); the landing step rebases and runs one e2e on the exact head.

The e2e A/B moved to exabox (00:55 PST 11-27 update, user: one load per job, every arm in the same job on the same
node, both nodes). The old one-arm blx04 chains A (`chain769a4`), B (`chain769b`) and the VBench watcher `vb769ab`
were stopped by pid group at about 01:40 PST; their finished units stand (sweeps 9216 and 6112, and `bal10`'s job
744). Chain C (`chain774c`, #774's) was left running; its submits go through `blx04-submit.sh`, so blx04's hold
gates it.

Batched runs (driver `tt-project/t769/test_t769_batch.py`, job script `tt-project/t769/exa769.sh`, root commit
`d108127bdff5`; the driver builds the pipeline once and switches the arm in the live blocks, `_apply_arm`, with a
start-up check that re-applying the built arm changes nothing). Arms: `base` (accurate, HiFi2 = today), `balanced`
(stage 1), `ffup` / `qkv` (balanced + one LoFi family, speed only), `lofi` (balanced + both), `rail` (lofi with
`MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS=2,3`). t2v only: exabox has no converted VAE encoder for fl2v, and a measurement
job may not convert weights.
- X = run `t769-x-1127T094159`, tree `t769`, node bh-glx-120-a07u08 (build job 240141 first): 10 s, case ex1,
  seeds 0-4, the four quality arms saved as mp4, `ffup` and `qkv` in the first 4 rounds, then a per-op diag clip
  for base, balanced and lofi.
- Y = run `t769-y-<stamp>` (the name is the `run=` line in `tt-project/state/runs/3024/submit-y2.log`, rc in
  `submit-y2.rc`; the submit was started detached at 01:50 PST and first waits for the `exabox` lock), tree `t769b`
  = a second git worktree of this branch's head at `/home/smarton/fasth3/data/t769/t769b` (a tree with a queued
  job of ours cannot be re-sent, and `submit.sh` resolves links, so a link to this worktree was refused: rc 5),
  node bh-glx-120-a07u02: 6 s, case ex1, seeds 0-3, four arms, no mp4, diag; then 10 s, case ex2, seeds 0-4, the
  four quality arms saved. Once Y has ended: `git worktree remove /home/smarton/fasth3/data/t769/t769b`.
Both `--time 10 --repeat 6 --wait-node 60`. Job count: 2 CPU-only build jobs, then about 4 device jobs per run
(the first mostly compiles kernels for the new tree) = about 8 jobs, 80 box-minutes, against about 18 one-arm jobs
(180 box-minutes, a model load each) left in the old plan. Dropped: the separate diag and 6 s units (now inside
the batch), fl2v clips, and a re-run of balanced 10 s on blx04.
Results per run after `tt-project/exabox/submit.sh fetch <run>`: `/home/smarton/fasth3/data/exabox/<run>/out/`
`gen_<arm>_t2v_<case>_s<seed>_f<frames>.json` (`cold` true = the arm's first clip of that job: a valid video, not
a timing sample; `job`, `round`), `diag_<arm>_f<frames>.json`, `arm_<arm>.json`, `load_<job>.json`, mp4s.

Finished measurements (never re-run):
- Sweep 6112 (job 741, `data/t769/sweep_b5664/sweep_6112.jsonl`): FF up table (6, 3, 16) 3.148 ms/call, best
  (8, 6, 16) subblock (4, 2) 2.494 ms = 32.7 ms/step; to_qkv table (4, 6, 16) 2.3105, best (8, 7, 12) subblock
  (4, 2) 1.8131 ms = 24.9 ms/step. The best blockings equal the 9216 ones: decision 3 below is settled, "short"
  = the long blocking, no code change; about 58 ms/step expected at 6 s t2v.
- Balanced 10 s on blx04 (job 744, t2v, 9 clips, `data/t769/out_balanced_f243/`): forwards 2-8 median 1778 ms,
  denoising 14.27-14.37 s, mean wall 16.76 s. Against #793's accurate runs on another commit (jobs 730/736,
  1873-1893 ms/step) that is about 100 ms/step lower, but it is not a same-job A/B: the paired answer is run X.

Sweep 9216 (job 725, 82 rows, `data/t769/sweep_b5664/sweep_9216.jsonl`), `pick769.py` (50 calls/step):
- FF up (5376, 7168): table (4, 3, 16) 4.476 ms/call; best (8, 6, 16) subblock (4, 2) fp32 off 3.814 ms =
  33 ms/step saved; with fp32 on, (8, 6, 16) subblock (2, 2) 3.868 ms = 30 ms/step.
- to_qkv (5376, 5376): table (4, 6, 16) 3.513 ms/call; best (8, 7, 12) subblock (4, 2) fp32 off 2.670 ms =
  42 ms/step saved; with fp32 on, (8, 7, 12) subblock (2, 2) 2.723 ms = 39.5 ms/step.
- So about 75 ms/step expected at 10 s; 70 of it comes from the blocking alone (M_block 8), about 6 from fp32 off
  (round-to-round spread is about 5%).

Decisions in `b113066194dd`:
1. BALANCED runs fp32 dest accumulation off, subblock (4, 2) on both layers (the spec's choice and the sweep's
   best; the spec's FF up subblock (2, 4) was slower). Fallback if quality fails: the same blockings with fp32 on,
   subblock (2, 2), which keep about 70 of the 75 ms/step.
2. The BH BALANCED pins are `bucketed=True`: they apply on the bucketed path only (the served one, the only one
   swept). Dynamic length keeps the ACCURATE pins.
3. "short" = the long blocking until the 6112 sweep lands. Only 6 s t2v (6112 rows) uses "short"; 6 s fl2v (6592)
   is "long". If the 6112 best beats the long blocking by more than about 2%, change "short", take a new snapshot
   and re-run only `bal6`.

Job 729 (sweep 6112, 23:41 PST) failed in 0.3 s on run769.sh's own identity guard: both sweeps share the folder
`sweep_<snap>` but the identity file held the row count. Fixed (an identity file per row count, root commit
`e08884f3fe66`); chain A's second try `s6112.2` runs the fixed script. Broker job ids repeat across epochs: read
`ls -t /var/log/tt-device-broker/*_<id>.log | head -1`.

Queue rules that cost time (both fixed in the root): chainlib retries a refused submit every 300 s by default
(`CHAIN_SUBMIT_WAIT=30` in chain769.sh, `375bc27e1396`); blx04-submit.sh's hold behind the attention chains now ends
after 20 s of a box free of FastH3 jobs (`571980ac08ae`). Every FastH3 submit script refuses while any FastH3 job is
running or queued, so chains race for the gap. After stopping a chain by pid, a last state line `<key> pending` makes
the relaunch return 14: append `<key><TAB>refused` first. `/home` is at 84%; the job guard stops at 85%.

## How 10Eros H3 is served on 4x8 (checked in sulphur's worker.py and the pipeline)

Bucketed (`MINIMAX_H3_DYNAMIC_LENGTH=0`), untraced, dense bucket ladder (a rung every 2048 rows), non-persistent CCL
buffers, 8 forwards (`num_inference_steps=9`). Rows per device: 10 s t2v 9216, 10 s fl2v 9728, 6 s t2v 6112, 6 s fl2v
6592. Length class "short" is up to 6144 rows per device, else "long": the 9216 sweep feeds "long", the 6112 sweep
"short"; 6 s fl2v is "long". 243 frames = 10 s, 158 frames = 6 s.

## Next steps, #769

1. `tt-project/exabox/submit.sh status <run>` for X and Y (exit 0 = ended), then `fetch <run>`. Read `run.rc`
   (`RUN_RC=0` passed) and `out/complete`. A run that ended without `complete` and without a failure: submit it
   again under a new `--name` with the plan cut to the clips that are missing (a new run folder starts empty).
2. Tables: `python3 tt-project/t769/sum769b.py /home/smarton/fasth3/data/exabox/<run X>/out <run Y>/out` (checked
   on made-up records only). Per arm and length: the median of forwards 2-8 over clips with `cold` false, denoising
   s and wall s; paired differences only between clips of the same round and the same `job`; the wall change split
   into steps, first forward, other sections and the rest; the per-op table from the diag clips. Stage 1 =
   balanced vs base, stage 2 = ffup, qkv, lofi, rail vs balanced. Keep rule: 38 ms/step or more at 10 s.
   Wait probe: `tt-project/t769/wait769x.sh <run>` (exit 0 = ended, or Y's submit failed).
3. Quality by #707's method on the saved mp4s (ex1/ex2 x seeds 0-4, t2v): link them into the layout `vb769.sh`
   expects (`data/t769/out_<arm>_f243/t2v_<case>_s<seed>.mp4`), then `tt-project/t769/vb769.sh base balanced lofi
   rail` detached (about 3 h for 40 clips; results in `data/t769/vb/`, `vbsum769.py` prints each arm against
   base). Stills: `ffmpeg -loglevel error -y -ss 3 -i <mp4> -frames:v 1 <png>`.
4. Delivery: stage 1 is `b113066194dd`; stage 2 needs one commit making the passing families the 10Eros default on
   Blackhole (the fidelity flags restore HiFi2), with CPU tests. Then the two tables, the landing spec and the
   draft-PR spec. Before `done`: new tests on the base, `ttp checks`, `ttp slop --diff b6a4576a6e21..HEAD`, the
   opus ponytail review, `tp-commit --check`.
5. blx04 is open again (order o128, user msg #1064, 01:51 PST): FastH3 shares it with users through the broker,
   jobs preemptable after `ttp occupancy blx04 --step test`, one model load and every arm that fits in 600 s per
   job; the bulk stays on exabox. Use it for what exabox cannot run (fl2v: blx04 has the converted VAE encoder);
   the batched driver needs a blx04 job script first (model: `run769.sh`). Never mix a blx04 number with an exabox
   number in one A/B.

Not mine: to_out and FF down (plan #775 task B). Sulphur owns the 8-thread cap and the LoFi SDPA A/B.

## #774 (step cache, First Block Cache, for 50-step base H3)

- Served check passes: sulphur serves base `h3` at 50 steps (`ltx_server/h3.py` `FULL_STEPS = 50`, worker.py
  `H3_STEPS` default), bucketed, untraced, dense ladder, one transformer call per step. The cache is for that path.
- Host code `fbdc36cd1a9f`: `models/tt_dit/models/transformers/minimax_h3/step_cache.py` (`FirstBlockCache`,
  decisions by `utils/dbcache.py`'s `DBCacheContext`), wired in `transformer_minimax_h3.py` (`run_blocks`, untraced
  only) and `pipeline_minimax_h3.py` (`_step_cache`, per `_denoise`). `MINIMAX_H3_STEP_CACHE="<threshold>[,<warmup
  steps>[,<max reused in a row>]]"`, unset = off. Metric: sum|change - reference| / sum|reference| of block 0's
  change (output - input, padding masked), reference = the last computed step's.
  CPU: `models/tt_dit/tests/unit/test_minimax_h3_step_cache.py` 17 passed; with the scheduler, policy, pins, fidelity
  and dbcache test files 245 passed, 1 skipped.
- Device tooling `tt-project/t774/` (root commit `f217ec7ab0ee`): `run774.sh <snap> pick <frames>` |
  `<snap> arm <name> <frames> <quality|speed> <cache>`, `test_t774_drive.py`, `submit774.sh` (refuses while a t769
  chain is live or any FastH3 job shows during 90 s: #774 goes last), `chain774.sh`, `c.plan`. Data:
  `/home/smarton/fasth3/data/t774`. Converted weights: `data/t774/dit_cache/all/minimax-h3/<component>/<variant>`
  are links to sulphur's base transformer and vision tower and to t648's/t772's encoders and decoders (read only; a
  cache hit writes nothing; never set `TT_DIT_CACHE_VERIFY`). Unverified until the first job: that today's code hits
  sulphur's `transformer_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16` (a miss would try to convert in the job and fail).
- Chain C = `chain774c` (detached from run 2957; done marker `tt-project/t774/c.done`): `pick6` then the uncached
  baselines `off6` (6 s, ex1/ex2 x seeds 0-4, mp4) and `off10` (10 s, ex1 x seeds 0-1).
  The pick job writes in `data/t774/pick_f158/`: `l1.json` (the device L1 sum against torch), `check.json` (4-step
  clips: off twice, then a never-reusing cache: it must match off as closely as off matches itself; also the dense
  step time and the forwards per `num_inference_steps`), `gen_dump_ex1|ex2.json` (50-step clips at threshold 1e-9:
  block 0's step-to-step change, `report.residual_diffs`), `thresholds.json` (thresholds a simulation puts at 50, 60
  and 70% reuse; the simulation is a lower bound), `gen_trial_<i>_<case>.json` and `pick.json` (real reuse, wall,
  ms per computed and per reused step).
- Next: read `pick.json`; pick the threshold reusing 60-70% of steps; add to a new plan `arm fbc 158 quality <tau>`
  and `arm fbc 243 speed <tau>`; compare with `off`; PSNR of the trial mp4s against the dump mp4s; the quality gate
  (VBench + frame look over 5 seeds against `off`). Stop if no threshold passes quality at 1.5x or more.
  Speed model: 1 / ((1 - f) + 0.05 f) = 2.4x at f = 0.61, 2.75x at f = 0.67 (NVIDIA: 67.35% reused, 27.2 -> 6.9 s).

## #774 chain C, state of 2026-11-27 02:00 PST

Chain C (`c.plan`) has stopped: its two pick jobs, blx04 broker jobs 763 (01:40 PST) and 767 (01:44 PST), were
cancelled before they started (`tt-device-mcp status 767`: "[CANCELLED before it started] cancelled by smarton: it
never ran"; not by this task), and two jobs without progress end a chain. They were submitted while this task was
exabox-only (the 01:15 PST fix): leaving chain C alive was this task's miss; no device time was used. Order o128
(01:51 PST) reopened blx04, so the pick alone runs again as plan `c2.plan` (detached `chain774c2` of run 3024, done
marker `tt-project/t774/c2.done`, log `tt-project/t774/c2.log`). Next for #774: once the pick is in, one batched
job with the uncached baseline and the cached arm at 6 s, then at 10 s (not `c.plan`'s one-arm `off6` / `off10`).
