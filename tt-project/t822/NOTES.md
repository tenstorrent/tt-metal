# Task 822 notes: state at 20:55 PST 11-27 (run 3343)

## Where it stands
- #822's code was built and measured in batch b821 (lead #821), not on this task's branch. Its three commits:
  08faf0b67c0 (Sol follows the prompt length at run time), d6365b59f89 (per-model presets behind `H3_SOL_ATTN=1`),
  6c2990900b6 (warm-up runs one dense and one sparse step). Below them are `ttp/t772-sol-land`'s four (333b1638c2b,
  27cecab027a, ecbea86ce3d, ed2adc7c6fd), carried as the 07:30 PST update ordered.
- All seven are in #880's branch (head 08f0023c32c) and in fix #929's head 2ddd6135864. Review #921 covered them;
  re-review #930 lands them on ltx-rt after its e2e. Not on ltx-rt at 20:55 PST.
- Branch `ttp/t822-sol-on-h3-in-serving-per-bucket-sol-stat` holds no commit of its own (it is origin/ltx-rt
  006e48b30d3): nothing of it to review or push. Do not put the seven commits on it: that queues a second review of
  code #921 already judged, beside #929.
- Wait: `landed:#880`. Then `tt-project/t822/finish822.sh` (the hand-off's on_pass_cmd) checks 6c2990900b6 is on
  origin/ltx-rt (`ttp landed`, so a rebase still counts) and writes `done.json` as the done hand-off. If it exits 1,
  the seven commits landed some other way or not at all: read `ttp landed --task 880` and the landing head's log.

## Cells
- cpu_tests: `ttp checks --target origin/ltx-rt` passed on 421b7614fb9 (run 3213) and on #880's head 08f0023c32c
  (4 checks). Not rerun here: no new commit.
- second_length_timing: blx04 jobs 896 (before, tree without the three commits) and 893 (after), LightX2V Turbo image
  job, 243 frames, 4 forwards (2 dense + 2 sparse), one gen per row. Rows:
  `/home/smarton/fasth3/data/t821/out/{before,after}/results.jsonl`.

  | request | before | after | where the time went |
  |---|---|---|---|
  | first after warm-up (p1_first) | 20.08 s, 6 denoise programs compiled | 16.43 s, 1 | step 2: 4.66 -> 1.89 s; to step 1: 6.05 -> 5.41 s |
  | first at a second prompt length (p2_first) | 16.64 s, 2 compiled | 11.70 s, 0 | step 2: 4.86 -> 1.91 s; to step 1: 5.13 -> 3.38 s |
  | back to a seen length (p1_back, p2_back) | 5.13, 5.16 s to step 1 | 3.42, 3.40 s to step 1 | the Sol state was rebuilt at every length change |
  | same length again (p1_again, p2_again) | 3.25, 3.36 s to step 1 | 3.28, 3.41 s to step 1 | unchanged |

  Steps: dense 2.59-2.60 s, sparse 1.89-1.91 s in both jobs. Digests: dense 50557c611c7253dd in both jobs (Sol off is
  bit-identical); the Sol clips are also the same before and after (acfd3cf2524bb03c, 6de107cf47aceefb).
  Job 893 is marked failed by two wrong checks in the driver (fixed in 6153787befa); its rows are whole.
- warmup_device: job 893's warm-up row has `dense_flags [true, false]` (before, job 896: `[true, true]`). Job 908: the
  pre-pass device unit tests, 12 passed, 24 skipped. The trace-memory part cannot run: job 902 (two traces per size)
  ended in 1.5 s, refused by the pipeline (pipeline_minimax_h3.py:875, "use_persistent_ccl_buffers=False relies on a
  host sync before each all-gather-matmul, which a traced denoise does not replay"). With the serving settings on 4x8
  the denoise is not traced, so Sol adds no trace memory (captures 0, trace region 0 bytes in both jobs).
- Warm-up time is not settled: the one-rung warm-up took 31.6 s before and 107.1 s after, but job 893 ran first and
  built 34 kernels against 20 (the Sol kernels now compile at warm-up, by design, and it also built kernels job 896
  then found on disk). One job each, not a clean comparison: follow-up.
- Presets on the device: job 900 (10Eros-Max preset) and job 904 (HyperFlow, picked from the adapter): clip and audio
  have the sha256 of the #828 sheet clips made with the explicit variables.
- e2e: run by the landing review (#930) on the landing head.

## Reconcile (to step 1 + steps + after denoise = clip; residue under 0.002 s in all 16 rows)
- p2_first before: 5.127 + 9.349 + 2.169 = 16.645 s; after: 3.381 + 6.398 + 1.925 = 11.704 s. The 4.94 s between them:
  1.75 s to step 1, 2.95 s in step 2 (the compile), 0.24 s after denoise (host side, not Sol).
- p1_first before: 6.051 + 9.134 + 4.890 = 20.075 s; after: 5.407 + 6.368 + 4.652 = 16.427 s. The 3.65 s: 0.64 s to
  step 1, 2.77 s in step 2, 0.24 s after denoise.
- Unprofiled wall times; no profile bucket is reported.

## Gap
- 10 s 10Eros-Max clip against NVIDIA's 3.73 s (gap table `/home/smarton/fasth3/private/gap-table/index.html`): dense
  16.9 s, with Sol 13.15 s (8 forwards), 1.03 s saved by #857's matmuls on ltx-rt: gap left 8.39 s with Sol on, about
  12.1 s as served today (10 s stays dense by default). This change takes 0 s off a steady clip: it removes what a
  change of prompt length cost with Sol on (1.7 s a request at 243 frames, 4.9 s the first time). No row of
  `bin/fasth3-rows-owners.json` names #822. Open cuts: Sol at 10 s once its audio holds, 2.44 s (#880, measured); the
  rest are the gap table's rows, listed with their seconds in the `gap` line of `done.json`.
- The hand-offs (`done.json` here, the run's result.json) come from one script: `state/runs/3343/gen822.py`.

## For sulphur (the coordinator sends it; this task wrote nothing to sulphur)
- Not on ltx-rt yet: it lands with #880's branch (fix #929, re-review #930). #880's note 102d5379a31b1d3a already
  tells sulphur to deploy once ltx-rt contains 08f0023c32c.
- Switch `H3_SOL_ATTN`, as on the head that lands (2ddd6135864, policy.py `SOL_PRESETS`, `SOL_DEFAULT_ON`):
  - unset: Sol runs only for 10Eros-Max v1.0 Turbo (file stem `v1t`, t2va pipeline) on clips up to 6 s (158 frames):
    tau 1.13, 3 dense steps, no dense blocks, sinks on. All else is dense: 10Eros-Max over 6 s, HyperFlow, LightX2V,
    standard H3.
  - `=1`: Sol at every length on the model's preset. HyperFlow: tau 1.0, 2 dense steps, 2 dense blocks, no sinks. A
    model with no preset: tau 1.0, 2 dense steps, 2 dense blocks, sinks.
  - `=0` (any other value): off.
  - `H3_SOL_TAU` and `H3_SOL_DENSE_STEPS` still override. #929 removes `H3_SOL_PRESET`, `H3_SOL_DENSE_LAYERS` and
    `H3_SOL_SINKS` (review #921).
- With Sol on, a new prompt length costs nothing: no compile, no recapture. Warm-up compiles the sparse kernels.
- 10Eros-Max (#880, jobs 907 and 923, 8 forwards, 3 dense + 5 sparse): 6 s clip 10.47 -> 8.19 s (forward 1.050 s
  dense, 0.753 s sparse; forwards and set-up -1.49 s, the other 0.78 s is the decode's host-side joining, not Sol).
  10 s with `H3_SOL_ATTN=1`: 16.85 -> 14.40 s (1.89 s dense, 1.396 s sparse; residue 0.01 s). 10 s is not on: served
  audio is 2.2 and 1.8 LU under dense.
- HyperFlow `hf` (#772, jobs 794 and 799, seeds 0-1, 8 forwards, 2 dense + 6 sparse): 6 s text 10.97 -> 9.35 s (step
  1193 -> 833 ms), 6 s image 12.07 -> 10.75 s (1305 -> 949 ms), 10 s text 20.11 -> 15.99 s (2238 -> 1600 ms), 10 s
  image 23.62 -> 18.02 s (2598 -> 1708 ms). These rows hold ms a step (steps 2-8) and the clip only: at 10 s the seven
  steps save 4.46 s (text) and 6.23 s (image) against clip savings of 4.12 and 5.60 s; the 0.34 and 0.63 s between
  are in to-step-1 and after-denoise, not split there. Do not turn HyperFlow on yet: after sulphur's export its audio
  is level with dense in 3 of 8 cells (#828); the look passes 8 of 8 and VBench is within the dense spread in 7 of 8.
- Still open: the landing; 10Eros-Max at 10 s (audio; #880's follow-up tries 4 and 5 dense steps); keyframe requests
  and 4-forward stream clips on the default (not measured, #880's follow-up); HyperFlow's audio; LightX2V's 10 s
  motion rows (#821; its default-on commit 125ca19e051 is held).

## Review items that did not block (#821's notes; review #921)
- Sol state stays allocated after switch-off or an adapter swap (follow-up with a device test).
- `SolPrepass.prepare` has a private-constants mode only device tests use.
- With dense_steps=0 the warm-up runs two sparse forwards.
- The route program's compile arg 6 is unused.
- `ttp slop` did not finish 3 times in #821's runs.
