# Task 1278: the device's 8-bit chunk join puts the decode switch on frame 17k+3

Worktree `tt-project/worktrees/t1278`, branch `ttp/t1278-fix-the-device-s-8-bit-chunk-join-puts-t`, base
ltx-rt `68ead95632ea`. Times PST.

## Step 1: the read (15:10 PST 2026-12-03, no device)

- The function: `_crossfade_uint8` in `models/tt_dit/models/vae/minimax_h3/temporal_minimax_h3.py` (blend two 8-bit
  frames with weights 1, .8, .6, .4, .2, `np.rint`). Only caller: `write_clip_part`, called by `assemble_clip_parts`
  (batch, 8 threads) and `StreamingClipAssembly._add` (streamed, 1 thread). `blend_clip_frames`' numpy branch is the
  same arithmetic on a whole seam; the tests use it as the reference.
- The chunks are 8-bit on the host: on the `yuv420` path the device converts and the host reads planar
  `(T, H*3//2, W)` uint8 (`vae_minimax_h3.py`, `_decode`). So a float fade on the host is not open without
  changing the device read-back.
- Served commit `3159993419c8`: the file is byte-identical to ltx-rt `68ead95632ea` (`git diff --quiet`): same fade.
- tt-metal main (`ef845e9eb28a`, the tree tasks 1186/1205 rendered from, and origin/main `33b770373827`): the same
  8-bit fade, `blend_clip_frames` in `vae_minimax_h3.py` line 190 (`np.clip(np.rint(head), 0, 255)`), called by
  main's `assemble_clip_parts` on the planar uint8 clips of its `yuv420` path. Main has no scratch-frame version.
- The authors' code: `diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py` (diffusers 0.40.0, in
  `/home/smarton/fasth3/data/t1124/venv-ref`): `_blend` lines 668-686 (float weights), `_decode` lines 793-830
  (line 823 `chunk = self._blend(overlap, chunk, self.frame_overlap, dim=-3)` on float tensors); the 8-bit
  conversion comes once, after the join, in the pipeline's postprocess.
- Task 1254's ranges: phase 3 "1.26-1.31" is the device's own frames (L.dev), leaves window 1.26 and grid 1.31;
  "1.26-1.35" covers L.dev and L.join (the CPU redo of the device's 8-bit join: leaves 1.29, grid 1.35). The
  sign-text window reads 1.09 / 1.11. The CPU arm (L.cpu) reads 1.00 in leaves and grid, 0.96 in the text window.

## Step 2: the change (commit `7a2733604bfa` on the task branch)

Way taken: keep the 8-bit fade and its per-thread scratch frames; `np.rint(a)` becomes `floor(a + thr)`, thr one
fixed per-pixel pattern per frame shape (`_fade_thresholds`, seed 0, values (r + 0.5)/256, kept by `lru_cache`).
Why not the float fade: the host never holds the chunks as floats (step 1). `blend_clip_frames`' numpy branch takes
the same thresholds, so the whole-seam reference test still pins the scratch-frame path. Adds per fade frame one
float add of the pattern (no time measured). No switch.

## Step 3a: CPU unit tests (15:16 PST)

Recipe: `harness/checks/h3-host-tests.sh`'s (`--noconftest -p fasth3_ltx_unit_fixtures`), by exact id, file
`models/tt_dit/tests/models/minimax_h3/test_temporal_stream_minimax_h3.py`:
- new: `test_one_level_apart_a_fifth_of_the_pixels_moves_at_each_fade_frame`, `test_equal_clips_fade_to_themselves`,
  `test_the_fade_is_the_float_blend_within_a_level_and_without_a_bias`: 3 passed.
- kept: `test_assembled_frames_are_the_whole_seam_blend` (6), `test_streamed_frames_are_the_batch_assembly` (18): passed.
  27 passed in all.
- `test_stitch_device_minimax_h3.py::test_temporal_crossfade_survives_the_yuv_conversion` (the 1 LSB bound): its file
  does not collect without a device conftest, so the test was called as a function: passed.
- On base `68ead95632ea`: the first new test fails (shares 1, 1, 1, 0, 0 against 1, .8, .6, .4, .2); the other two
  pass there (they pin what must not change: equal frames, the bound and no bias).

## Step 3b: the saved decodes (plan, written 15:24 PST before the first run)

Script `join1278.py` (this folder), run as
`fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I -B join1278.py <worktree>`.
It reads task 1254's four saved single decodes of job 366's latents (`/home/smarton/fasth3/data/t1254/L/dec`),
makes each the device's planar 8-bit YUV clip (task 1254's `bt601`), and joins them with the worktree's own
`split_clip` and `assemble_clip_parts` (the production path, new thresholds): `L.new`, written to
`/home/smarton/fasth3/data/t1278/L/join-new.yuv`. Read beside it, frames 0-68, t0 9, task 1254's measure:
`L.cpu` (the authors' float join), `L.join` (the old 8-bit join) and `L.dev` (job 366's own frames).

Pass lines of step 3 (from the spec), judged on the lossless frames, which is where read17.py reads and where
the spec's 1.26-1.35 against 1.00 comes from:
- phase 3 of `L.new` within 0.05 of `L.cpu`'s in the leaves window and in the grid;
- R17 of `L.new` within 0.05 of `L.cpu`'s in the leaves window and in the grid.
The text window and the export rows (x264 veryfast crf 17 from the lossless frames) are given beside them and
are not pass lines: on task 1254's exports phase 3 already reads 1.85-2.60 with a rest of 0.11-0.19 grey
levels, so a 0.05 line there would judge the encoder. A difference over 0.05 there is still said plainly.

Grain check: the difference strips `L.new` against `L.cpu` beside `L.join` against `L.cpu` (text, leaves and
the stillest grid box) at the fade frames, read by eye; and three numbers per window: the share of pixels
that differ per fade frame, whether the same pixels differ at two seams more often than chance (lift), and
the spread of the per-pixel mean signed difference over the 12 fade frames (a fixed grain does not average
out). A fixed grain visible in a strip = stop and report (the float fade is not open: step 1).

## Step 3b: result (15:28 PST run, read 15:40 PST) - MISS by 0.011 and 0.007

Rows: `rows-3b.txt`, `rows-3b.json` (this folder). Lossless frames 0-68, t0 9, 3 samples at phase 3 (thin).
Strips: `/home/smarton/fasth3/private/flicker-17/t1278/{diff,zoom}-{text,leaves,still-box}.png`.

Check of the tool: `L.new` differs from task 1254's `L.join` (old 8-bit join) only at frames 18-21, 35-38,
52-55, by at most 1 level, in all planes; nowhere outside the fade frames.

| lossless, against L.cpu (float join) | leaves phase 3 | leaves R17 | grid phase 3 | grid R17 | text phase 3 | text R17 |
|---|---|---|---|---|---|---|
| L.cpu (the authors' float join)      | 0.997 | 1.731 | 1.002 | 2.034 | 0.965 | 1.555 |
| L.dev (job 366's device frames)      | 1.264 (+0.267) | 1.702 (-0.029) | 1.307 (+0.305) | 1.925 (-0.109) | 1.091 (+0.126) | 1.547 (-0.008) |
| L.join (old 8-bit join, CPU redo)    | 1.293 (+0.296) | 1.691 (-0.040) | 1.348 (+0.346) | 1.982 (-0.052) | 1.107 (+0.142) | 1.535 (-0.020) |
| L.new (this commit's join)           | 1.058 (+0.061) | 1.725 (-0.006) | 1.059 (+0.057) | 2.019 (-0.015) | 0.996 (+0.031) | 1.553 (-0.002) |

Pass lines: R17 holds (leaves -0.006, grid -0.015). Phase 3 is over the 0.05 line in both pass windows
(leaves +0.061, grid +0.057). **Step 3b misses.** By the spec nothing lands from this task; the commit is a proposal.

What is left, leaves window, profile at phases 1-5 (frames 17k+1..17k+5):
L.cpu 1.91 0.89 1.00 1.15 1.62; L.join 1.86 0.91 1.29 1.17 1.58; L.new 1.93 0.94 1.06 1.20 1.65.
The step at 17k+3 is gone (+0.29 -> +0.06). The new join stands +0.02 to +0.06 over the float join on each of
the five frames instead: s by frame (grey levels), seam 1 frames 18-22, new minus float +0.030 +0.043 +0.051
+0.039 +0.033 (sum 0.196); old minus float -0.007 +0.023 +0.196 +0.022 +0.001 (sum 0.235). My reading: this
is the price of rounding twice in 8 bits (the chunks are rounded on the device, then the blend is rounded
again); an unbiased second rounding of a fraction f has spread f(1-f), more than one rounding of a float. A
threshold pattern can spread it evenly, which it now does, and cannot remove it. Narrower thresholds would put
the switch back on frame 17k+3. To equal the float join the overlap frames must reach the host with more than
8 bits, or be blended on the device before the 8-bit conversion: a device change, not this task's.

Export rows (x264 veryfast crf 17 from the lossless frames; not pass lines), phase 3 / R17 against L.cpu's:
leaves L.new -0.001 / -0.002 (L.join +0.106 / -0.018); grid L.new -0.116 / +0.072 (L.join +0.320 / +0.050);
text L.new +0.107 / +0.019 (L.join +0.395 / +0.018). Over 0.05 in the grid and the text window, both ways.

Grain (new and old join minus float join, luma, the 12 fade frames of 3 seams):
- largest difference 1 level for both. Share of pixels that differ per fade frame 1-4: leaves new 0.20-0.23,
  old 0.13-0.16; text new 0.17-0.21, old 0.11-0.15; still box new 0.08-0.11, old 0.05-0.09. The new join
  differs from the float join at more pixels than the old one did (unbiased rounding), without the common step.
- same pixels at seams 1 and 2, over chance: new x1.10-1.32, old x1.06-1.28: about the same (the picture
  decides where, not the pattern).
- the sign of the difference follows the threshold pattern: per-pixel mean signed difference over the 12 fade
  frames, new 0.14-0.24 levels rms where independent frames would give 0.09-0.13 (old: 0.07-0.10 against
  0.08-0.11), correlation with the thresholds 0.60-0.80 (old 0.00). So a fixed pattern of about 0.1-0.2 grey
  levels rms exists on fade frames 1-4, as the design implies.
- by eye (an AI's read): the picture rows of float join and new join look the same at native size in all
  three windows, no pattern, no seam. The |difference| x 64 strips of new and old look alike (single-level
  dots, new denser), no repeated pattern from frame to frame. Only the x128 mean-signed panel of the still box
  shows a finer salt-and-pepper texture for new than for old. Not a visible grain; reported, as the spec asks.

## Step 3b check: other threshold patterns (15:41 PST) - the miss is not the luck of seed 0
`seeds1278.py <tree> 1 2 3` (rows-3b-seeds.json): the same join with the pattern drawn from seeds 1, 2, 3.
No seed is picked by its result; the commit keeps seed 0. Lossless frames 0-68, t0 9, against L.cpu:

| seed | leaves phase 3 | grid phase 3 | text phase 3 | leaves R17 | grid R17 |
|---|---|---|---|---|---|
| 0 (the commit) | 1.058 (+0.061) | 1.059 (+0.057) | 0.996 (+0.031) | 1.725 (-0.006) | 2.019 (-0.015) |
| 1 | 1.055 (+0.058) | 1.064 (+0.062) | 0.992 (+0.027) | 1.722 (-0.009) | 2.020 (-0.014) |
| 2 | 1.057 (+0.060) | 1.060 (+0.058) | 0.994 (+0.029) | 1.724 (-0.007) | 2.023 (-0.011) |
| 3 | 1.057 (+0.060) | 1.056 (+0.054) | 0.996 (+0.031) | 1.725 (-0.006) | 2.022 (-0.012) |

All four read +0.054 to +0.062 at phase 3 in leaves and grid: the rest is what any 8-bit fade of 8-bit
chunks leaves (rounding twice), not this pattern.

## Steps 4-6: not run (decided 15:43 PST)
- Step 3b missed its line, and the spec says: "If a test misses: land nothing and return the numbers as a
  proposal." So there is no landing head for step 5's "device test on the exact landing head".
- The line was not free either: at 15:37 PST the blx04 broker showed job 527 (task 1277) running and jobs 528
  and 529 of task 1253 queued, with task 1253's chains e and f alive. The line rule forbids a submit then.
- No device rule was written, no device clip of this head exists, no job was submitted: 0 jobs, 0 box-minutes.
- Nothing landed, no note to sulphur. Code commit 7a2733604bfa stays on branch
  ttp/t1278-fix-the-device-s-8-bit-chunk-join-puts-t as the proposal.

## Proposal (for the coordinator)
A. Land 7a2733604bfa with the line it reaches: phase 3 within 0.07 of the float join (it reads +0.061 leaves,
   +0.057 grid, from +0.296 and +0.346 with the old fade: about a fifth of the addition is left), R17 within
   0.05. Before the landing: the device test of step 5 on the landing head (one blx04 job, job 366's request
   and noise), rule written first. The device's own frames read 0.03-0.04 lower at phase 3 than the CPU redo of
   the old join, so the device clip may read near +0.02 to +0.03; untested.
B. For "within 0.05" on the saved decodes, the overlap frames must be blended before they are rounded to
   8 bits: either the device hands the 10 overlap frames of each 28-frame clip to the host with more than
   8 bits, or the device blends them itself before its YUV conversion. Both change the device side of the
   decode and add work per chunk; not this task's change.
The change in A adds one float add of a per-pixel pattern per fade frame on the host (5 of every 17 frames),
in the scratch frames the fade already uses. No time was measured.

## Wrap-up (15:47 PST)
- Independent review (fresh context, opus, the spec and `git diff 68ead95632ea..7a2733604bfa` only): pass, two
  nits. (1) the first decode at a new frame shape lets up to 8 join threads each build the pattern once (about
  30 MB of temporary memory a thread, one time); drawing it as uint8 would shrink that but changes the pattern,
  so it was left for the landing task, which reruns the rows anyway. (2) of the three new tests only
  `test_one_level_apart_...` fails on the old code; the other two guard what must not change.
- `ttp slop --diff 68ead95632ea..HEAD`: "models: magic +4" (256, 0.5 in the pattern; 0, 255 were there).
- `ttp checks` on 7a2733604bfa: started 15:45 PST, result in the run folder (state/runs/4643/checks.out).
- State at hand-off: nothing landed, nothing pushed, no device job, no note to sulphur. The branch
  `ttp/t1278-fix-the-device-s-8-bit-chunk-join-puts-t` holds the one code commit; it must not go to ltx-rt
  without the decision in "Proposal".

## Checks (read 15:49 PST)
- `ttp checks --detach` on `7a2733604bfa`: 4 checks passed (push-branch-code-only, ltx-unit-tests, ltx-ref-tests,
  h3-host-tests), exit 0. The rerun of the 3 added tests was SKIPPED, not passed: the checks collect none of them,
  because `tt-project/harness/checks/h3-host-tests.sh` does not list `test_temporal_stream_minimax_h3.py`
  (follow-up in the hand-off). The 27 tests of that file were run by exact id in step 3a.
- Hand-off: done, nothing landed, `no_push`; result.json in run 4643.

## First-pass rows: PSNR-Y and PCC against the float join (15:50 PST, `psnr1278.py`, `rows-psnr.json`)
Luma, lossless frames 0-68 of the saved decodes, against L.cpu. "fade" = the 15 fade frames (17-21, 34-38, 51-55).
| arm | PSNR-Y all | PCC all | PSNR-Y fade | PCC fade |
|---|---|---|---|---|
| L.join (old 8-bit join, CPU redo) | 65.08 | 0.999995 | 58.45 | 0.999978 |
| L.new (commit 7a2733604bfa) | 63.52 | 0.999993 | 56.89 | 0.999968 |
| L.dev (job 366's device frames) | 51.79 | 0.999905 | 51.60 | 0.999902 |
Read: the new fade is 1.6 dB further from the float join on the fade frames than the old one. That is the price
of the spread: a pixel's rounding error is up to 1 level with its own threshold, up to 0.5 with round-to-nearest
(error power about twice). Both stay far above what the device's own decode reads against the CPU decode
(51.6-51.8 dB), so the join's rounding is not what sets the device clip's PSNR. A first-pass cost, reported.

- 15:52 PST: the whole file `test_temporal_stream_minimax_h3.py` on `7a2733604bfa`: 31 passed (the 27 above and the 4 stream-error tests).

## De-slop count answered (15:55 PST): "models: magic +4" stays, head not amended
- The four literals: 256 twice and 0.5 in `_fade_thresholds`, 8 in its `lru_cache(maxsize=8)`.
- 256 = the number of threshold levels; 0.5 puts each threshold at a half step of 1/256. So no threshold is 0 or 1
  or sits on a blend fraction k/5, and a whole-number blend stays itself in float32 (a plain `rng.random()`
  would not: 100 + 0.99999994 rounds to 101). The docstring beside them states the rule.
- 8 bounds the cache to a handful of frame shapes (about 6 MB each at 1344x768).
- No function or constant in the tree already decides this (git grep: dither, thresholds, LEVELS: none).
- The head is a shelved proposal, so it was not amended (the posted notes name 7a2733604bfa). The landing
  follow-up names the level count as one constant when it re-draws the pattern.
