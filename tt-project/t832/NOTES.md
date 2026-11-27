# t832: low-res first steps, clean timed rows on four H3 models and the VBench verdict

Times are PST (2026-11-27). Worker runs: 3138 (started 07:51).

## Job plan (written before the first submit)

All device work is on exabox through `tt-project/exabox/submit.sh`, one model load per job, node `auto`
(cleared nodes: bh-glx-120-a07u02, bh-glx-120-a06u08; a07u08 is on the keep-off list).

| Step | Jobs | Limit each | Box-minutes (expected / at most) | What |
|---|---|---|---|---|
| 1 | 1 (a repeat only if cut) | 25 min | 10 / 25 | 10Eros-Max 10 s Sol: 4 forwards default x3, k=2@2/3 x3 (the stop condition), then 8 forwards default, k=2, k=4 |
| 3a | 3 cold jobs | 30 min | 60 / 90 | convert the standard H3, HyperFlow and LightX2V transformers once (outside any timed gen) |
| 3b | 6 | 15-30 min | 90 / 150 | per model 10 s and 6 s: default and arms in repeated blocks, 2 seeds, clips kept |
| total | 10 | | about 160 / 265 | steps 3a and 3b only if step 1 saves 1.0 s or more |

## Findings before any job

- The switch is task #789's (`MINIMAX_H3_LOWRES_STEPS`, `MINIMAX_H3_LOWRES_SCALE`), code head d2306e205dc8. Exabox
  tree `t789b` holds that head, built, with #789's 243-frame Sol kernels. My local worktree for the submit:
  `/home/smarton/fasth3/data/t832/wt/t789b` (detached at d2306e205dc8; no code change).
- **Optional cell (784x448) cannot run without a code change.** The patch size is [1, 2, 2]
  (`/home/smarton/models/minimax-h3/transformer/config.json`); 784x448 is latent 49x28 and 49 is odd, so the
  switch refuses it ("does not apply to this request"). The nearest sizes it takes: 768x448 (latent 48x28, scale
  4/7 of the width only, not one scale) or 896x512 (56x32, scale 2/3). Reported as unrunnable.
- **Sol settings on this tree.** The t789 tree has `H3_SOL_ATTN` and `H3_SOL_TAU` only. #772's schedule switches
  (`H3_SOL_DENSE_STEPS`, `H3_SOL_DENSE_LAYERS`, `H3_SOL_SINKS`: commits 88b055a0d294, 60a701ca0a6f) are not on
  ltx-rt and touch `_set_sol_attention`, which the low-res switch also changes. Merging them is a pipeline change,
  which this task does not make. So HyperFlow and LightX2V run with plain `H3_SOL_ATTN=1` (#772's arm `d1`: 1
  dense step, 2 dense layers, sinks) and standard H3 runs dense; #772's own picks (`hf`, `d2`, `nv10`) cannot run
  beside the low-res switch until both are on one branch.
- **What exabox lacks for step 3 (08:00 PST):** the two LoRA files (on blx04 in
  `/home/smarton/models/lightx2v-h3-turbo/`, 4.2 G) and every converted transformer but 10Eros-Max's
  (`/data/smarton/fasth3/dit_cache/` holds only `eros`). The standard H3 raw transformer is there
  (`models/minimax-h3`).
- The Sol pre-pass race at 243 frames (#794's fix a182fbb4a6a5, not on ltx-rt, not in the t789 tree) changes the
  picture of a 10 s Sol clip from run to run, not its time. Step 1 only times.

## State

See the end of this file.
