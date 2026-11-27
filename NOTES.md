# t769 notes (10Eros-Max non-attention matmuls; batch member #774 below)

## Where it stands (2026-11-26 22:45 PST)
- Code on this branch (base ltx-rt b6a4576a6e21): 6416a68287ed (BH BALANCED pins for to_qkv and FF up, provisional
  blockings), 4b78db4b90bf (MINIMAX_H3_FF_UP_MM_FIDELITY / MINIMAX_H3_QKV_MM_FIDELITY), 5664d0bbdea5 (pin override
  takes a 6th field). 30 CPU tests pass:
  `python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider models/tt_dit/tests/unit/test_minimax_h3_agmm_pins.py models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py`
  (env: python_env of the project root, LD_LIBRARY_PATH/TT_METAL_HOME/PYTHONPATH on this worktree's build).
- Tooling: tt-project/t769/ in the project root (tp-commit 7fb2edf2c05b, c046f29ab01b). Data: ~/fasth3/data/t769.
- Device jobs run a snapshot of models/tt_dit (`snap769.sh <name> [commit]` -> data/t769/snap/<name>), so edits in
  this worktree (also #774's) do not move a queued arm. Snapshot b5664 = 5664d0bbdea5.
- Chain A is running detached (chain769a2, plan tt-project/t769/a.plan, state a.state, results a.results, done a.done):
  sweep 9216, sweep 6112, base arm 10 s quality set (20 clips with mp4), base arm 6 s speed set, base diag 10 s.

## How 10Eros H3 is served on 4x8 (checked in sulphur's worker.py and the pipeline; corrects my earlier note)
- Bucketed (MINIMAX_H3_DYNAMIC_LENGTH=0), untraced (the H3 pipeline does not read LTX_TRACED; trace_denoise is
  quad-only), dense bucket ladder (a rung every 2048 rows), non-persistent CCL buffers (a host sync before each AGMM).
- Rows per device: 10 s t2v 9216, 10 s fl2v 9728, 6 s t2v 6112, 6 s fl2v 6592. Length class "short" is <= 6144, so
  6 s fl2v is in the "long" class. #765's 9216 for 10 s is right. (t764's driver ran 9600 / 6112: no dense ladder.)

## Next step (wake once both data/t769/sweep_b5664/sweep_{9216,6112}.complete exist, or a.done)
1. `python3 tt-project/t769/pick769.py ~/fasth3/data/t769/sweep_b5664` -> best blocking per layer and row count.
2. Put the picks in AGMM_PINS[BLACKHOLE_COMPUTE_GRID][BALANCED] (9216 -> "long", 6112 -> "short"), drop the
   PROVISIONAL comment, update the CPU tests, commit. A (2, 2) fp32-on winner is a blocking-only gain: note it.
   AgmmLayerPin.transpose_core_grid is one value per pin: per-class orientation needs a small code change.
3. `snap769.sh <name>` of that commit, then chain B (b.plan):
   balanced 10 s quality, balanced 6 s speed -> stage 1 by the 38 ms/step rule at 10 s (S1);
   ffup_lofi 10 s speed and qkv_lofi 10 s speed on S1 (drop a family under 38 ms/step);
   final arm (S1 + passing families) 10 s quality + 6 s speed + diag 10 s.
4. VBench (data/t707/vbench_env, tt-project/t444/vb444.py) and stills over the 20 base and 20 final clips,
   #707's within-spread rule; tables; delivery commits; landing and draft-PR follow-up specs.

## #774 (step cache for 50-step H3), not started
- Step 1 first: how sulphur serves `h3` (H3_STEPS, h3.FULL_STEPS in ltx_server/worker.py); stop if under 20 steps.
