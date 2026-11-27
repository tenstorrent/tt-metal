# t769 notes (10Eros-Max non-attention matmuls; batch member #774 below)

## Where it stands (2026-11-26 23:50 PST)

Branch `ttp/t769-10eros-max-non-attention-matmuls-user-97`, base origin/ltx-rt `b6a4576a6e21` (also the build).
Code commits: `6416a68287ed` stage 1 pins (provisional) + tests, `4b78db4b90bf` stage 2 flags + test,
`5664d0bbdea5` pin override sixth field, `7c2275e0acbe` `MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS` (plan #775's rail),
`fbdc36cd1a9f` #774's step cache (host code + 17 tests), `b113066194dd` the swept BH BALANCED pins (stage 1's
delivery commit: pruned 10Eros on Blackhole already defaults to BALANCED, `MINIMAX_H3_AGMM_MODE=accurate` restores
today's table). All Python only; the worktree build is unchanged.

Tooling: `tt-project/t769/` (run769.sh, test_t769_sweep.py, test_t769_drive.py, snap769.sh, blx04-submit.sh,
chain769.sh, pick769.py, sum769.py, a.plan, b.plan) and `tt-project/t774/` (below). Data:
`/home/smarton/fasth3/data/t769`. Snapshots (`data/t769/snap/`): `b5664` = `5664d0bbdea5` (chain A), `bfbdc` =
`fbdc36cd1a9f` (#774), `bb1130` = `b113066194dd` (chain B).

Chains (detached from run 2957; each has `<plan>.done`, `.state`, `.log`, `.results` in `tt-project/t769/`):
- A = `chain769a4`, `a.plan`: sweep 9216 (done), sweep 6112, base 10 s quality, base 6 s speed, base diag.
- B = `chain769b`, `b.plan` on `bb1130`: balanced 10 s quality, FF up LoFi 10 s speed, to_qkv LoFi 10 s speed,
  balanced 6 s speed. Launched 23:43 PST. A and B race for the same one-FastH3-job gap; either order is fine.
No e2e number yet.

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

1. When `tt-project/t769/wait769.sh` passes (the four decision arms are complete, or both chains ended): `python tt-project/t769/pick769.py /home/smarton/fasth3/data/t769/sweep_b5664`
   for the 6112 rows (decision 3 above). `cat tt-project/t769/{a,b}.results` for failed lines.
2. `python tt-project/t769/sum769.py base balanced ffup qkv`: stage 1 is kept when the 10 s saving is at least
   38 ms/step (else S1 = accurate and the two LoFi arms are redone on accurate); a LoFi family is kept at 38 ms/step
   or more against `balanced`.
3. Chain D (`d.plan`, same launch as B with name `chain769d`): `lofi10 bb1130 arm lofi 243 quality <S1> <ff> <qkv>`,
   `lofi6 bb1130 arm lofi 158 speed <S1> <ff> <qkv>`, `lofidiag bb1130 diag lofi 243 <S1> <ff> <qkv>`, and the rail
   arm `rail10 bb1130 arm lofirail 243 quality <S1> <ff> <qkv> 2,3` (22:35 PST amendment).
4. Quality by #707's method on the saved mp4s (ex1/ex2 x t2v/fl2v x seeds 0-4): `tt-project/t769/vb769.sh <base
   arm> <arm>...` (VBench env and weights of `data/t707`, results in `data/t769/vb/`, then `vbsum769.py` prints each
   arm against the base by `vbsum707.py`'s rule; checked: it reproduces #707's table from #707's logs). `vb769ab`
   is detached from run 2957 with `T769_VB_WAIT=1`: it starts on base and balanced once both quality sets are
   complete (about 3 h for 40 clips). For chain D: `T769_VB_WAIT=1 vb769.sh base lofi lofirail`, detached.
   Stills: `ffmpeg -loglevel error -y -ss 3 -i <mp4> -frames:v 1 <png>`.
5. Delivery: stage 1 is `b113066194dd`; stage 2 needs one commit making the passing families the 10Eros default on
   Blackhole (the fidelity flags restore HiFi2). Then the two tables, the cross-chip matmul time left per op from
   the diag, the landing spec and the draft-PR spec. Before `done`: new tests on the base, `ttp checks`,
   `ttp slop --diff b6a4576a6e21..HEAD`, the opus ponytail review, `tp-commit --check`.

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
