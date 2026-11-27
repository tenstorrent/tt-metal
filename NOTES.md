# t769 notes (10Eros-Max non-attention matmuls; batch member #774 below)

## Where it stands (2026-11-26 23:45 PST)

Branch `ttp/t769-10eros-max-non-attention-matmuls-user-97`, base origin/ltx-rt `b6a4576a6e21` (also the build).
Code commits: `6416a68287ed` stage 1 pins (blockings PROVISIONAL) + tests, `4b78db4b90bf` stage 2 flags + test,
`5664d0bbdea5` pin override sixth field, `7c2275e0acbe` `MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS` (plan #775's rail),
`fbdc36cd1a9f` #774's step cache (host code + 17 tests). All Python only; the worktree build is unchanged.

Tooling: `tt-project/t769/` (run769.sh, test_t769_sweep.py, test_t769_drive.py, snap769.sh, blx04-submit.sh,
chain769.sh, pick769.py, sum769.py, a.plan) and `tt-project/t774/` (below). Data: `/home/smarton/fasth3/data/t769`.
Snapshots (`data/t769/snap/`): `b5664` = `5664d0bbdea5` (chain A), `bfbdc` = `fbdc36cd1a9f` (#774).

Chain A = `chain769a4` (detached from run 2957; done marker `tt-project/t769/a.done`, state `a.state`, log `a.log`,
results `a.results`): sweep 9216, sweep 6112, base 10 s quality, base 6 s speed, base diag. No e2e number yet.
- sweep 9216 done (job 725, 82 rows, `data/t769/sweep_b5664/sweep_9216.jsonl`). `pick769.py` (50 calls/step):
  - FF up (5376, 7168): table (4, 3, 16) 4.476 ms/call; best (8, 6, 16) subblock (4, 2) fp32 off 3.814 ms =
    33 ms/step saved; with fp32 on, (8, 6, 16) subblock (2, 2) 3.868 ms = 30 ms/step.
  - to_qkv (5376, 5376): table (4, 6, 16) 3.513 ms/call; best (8, 7, 12) subblock (4, 2) fp32 off 2.670 ms =
    42 ms/step saved; with fp32 on, (8, 7, 12) subblock (2, 2) 2.723 ms = 39.5 ms/step.
  - So about 75 ms/step expected at 10 s, and 70 of it comes from the blocking alone (M_block 8), not from fp32 off.
- sweep 6112: pending in the queue when this was written.

Queue rules that cost time (both fixed in the root): chainlib retries a refused submit every 300 s by default
(`CHAIN_SUBMIT_WAIT=30` in chain769.sh, `375bc27e1396`); blx04-submit.sh's hold behind the attention chains now ends
after 20 s of a box free of FastH3 jobs (`571980ac08ae`). Every FastH3 submit script refuses while any FastH3 job is
running or queued, so chains race for the gap. After stopping a chain by pid, a last state line `<key> pending` makes
the relaunch return 14: append `<key><TAB>refused` first. `/home` is at 84%; the job guard stops at 85%.

## How 10Eros H3 is served on 4x8 (checked in sulphur's worker.py and the pipeline)

Bucketed (`MINIMAX_H3_DYNAMIC_LENGTH=0`), untraced, dense bucket ladder (a rung every 2048 rows), non-persistent CCL
buffers, 8 forwards (`num_inference_steps=9`). Rows per device: 10 s t2v 9216, 10 s fl2v 9728, 6 s t2v 6112, 6 s fl2v
6592. Length class "short" is up to 6144 rows per device, else "long": the 9216 sweep feeds "long", the 6112 sweep
"short". 243 frames = 10 s, 158 frames = 6 s.

## Next steps, #769

1. Once `data/t769/sweep_b5664/sweep_6112.complete` exists: `python tt-project/t769/pick769.py
   /home/smarton/fasth3/data/t769/sweep_b5664`. Write the picks into `AGMM_PINS[BLACKHOLE_COMPUTE_GRID][BALANCED]`
   in `agmm_config.py` (9216 -> "long", 6112 -> "short"), drop the PROVISIONAL comment, update
   `test_minimax_h3_agmm_pins.py` and `test_minimax_h3_mm_fidelity.py`, commit. `snap769.sh <name> HEAD`.
2. Chain B (`b.plan`, launched like chain A): `bal10 <snap> arm balanced 243 quality balanced hifi2 hifi2`,
   `bal6 <snap> arm balanced 158 speed balanced hifi2 hifi2`, `ffup10 <snap> arm ffup 243 speed balanced lofi hifi2`,
   `qkv10 <snap> arm qkv 243 speed balanced hifi2 lofi`. It may run beside chain A (they share the one-job rule).
3. `python tt-project/t769/sum769.py base balanced ffup qkv`: stage 1 is kept when the 10 s saving is at least
   38 ms/step (else S1 = accurate and the two LoFi arms are redone on accurate); a LoFi family is kept at 38 ms/step
   or more against S1. Then the final arm: `arm lofi 243 quality <S1> <ff> <qkv>`, the same at 158 speed, a `diag`
   of it, and the rail arm `arm lofirail 243 quality <S1> <ff> <qkv> 2,3` (22:35 PST amendment).
4. Quality by #707's method on the saved mp4s (base, balanced, lofi, lofirail; ex1/ex2 x t2v/fl2v x seeds 0-4):
   `vb769.sh` is still to write (VBench env `~/fasth3/data/t707/vbench_env`, `tt-project/t444/vb444.py <mp4>
   <arm>_<tag>`, 6 at a time, nice 19; `vbsum707.py`'s rule: worse when the gap is over the baseline's seed sd and
   over 2 x the gap's se). Stills: `ffmpeg -loglevel error -y -ss 3 -i <mp4> -frames:v 1 <png>`.
5. Delivery: one commit per passing stage with the new setting as the 10Eros default on Blackhole
   (`MINIMAX_H3_AGMM_MODE=accurate` and the fidelity flags restore today's), the two tables, the cross-chip matmul
   time left per op from the diag, the landing spec and the draft-PR spec. Before `done`: new tests on the base,
   `ttp checks`, `ttp slop --diff b6a4576a6e21..HEAD`, the opus ponytail review, `tp-commit --check`.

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
