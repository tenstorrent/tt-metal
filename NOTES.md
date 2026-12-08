# Task 1520: ErosMax colour trims at the other served two-pass shapes

Branch `ttp/t1520-erosmax-colour-trims-the-other-served-le`, based on ltx-rt 7855d92e9333. Obligation o569.

## Pass lines (written 2026-12-08 11:05 EST, before any clip of this task was rendered or opened; never rewritten)

For each shape, ErosMax v1t, two passes (8 small + 3 full, learned upscaler, LCM), hedgehog ex4 start picture,
seeds 42, 43 and 44, trims on (arm 2p) against its trims-off twin (arm 2o = 2p with MINIMAX_H3_CHROMA_RAMP_TRIM=0)
from the same noise, same job, same box:

1. Colour: chroma magnitude against the start picture within 0.98 to 1.02 at frames 0, 8, 24, 120 and the last
   frame (n-1; a clip shorter than 121 frames has no frame 120 and is read at 0, 8, 24 and last), on every seed.
2. Luma: mean luma of each of those frames within 0.5 grey level of the twin's.
3. Still-pixel flicker not worse than the twin: at most 1.03 x the twin's, luma and chroma each.
4. Frame-0 sharpness not worse than the twin: at least 0.99 x the twin's.

A shape needs the trims when its trims-off clip is beyond 1.02 at any of line 1's frames on any of the three
seeds. A shape with no ramp beyond 1.02 gets a note and no change. A shape that needs them lands when lines 1-4
hold on all three seeds; a shape that needs them and fails a line does not land and is reported with its rows.

Definitions, fixed with the lines (script `tt-project/t1520/rows1520.py`, on the raw yuv420 output, limited range):
- chroma magnitude of a frame: the tree's own `chroma_ramp._magnitude` (mean hypot(U-128, V-128) inside the 8 px
  border); of the start picture: the tree's own `chroma_ramp._picture_magnitude`. The row is frame / picture.
- luma: mean Y of the whole frame.
- still pixels: the quarter of the 16x16 luma blocks whose block mean moves least over the clip (lowest temporal
  standard deviation of the block mean in the trims-off twin; the same blocks for both arms). Flicker: mean
  |frame t - frame t-1| over those pixels and all frames, for Y, and for U and V (the same blocks on the chroma
  grid).
- frame-0 sharpness: variance of the 4-neighbour Laplacian of frame 0's Y. Read too against the start picture's Y
  (sharpness ratio, mean luma difference, highlights (picture Y > 180) and shadows (picture Y < 60) apart).
- A number is quoted only after the frame-difference video and crops show the same thing.

## Shapes (FastH3's two-pass list, /home/smarton/fasth3/private/two-pass-shapes/TABLE-SHAPES.txt)

1344x768: 4, 5, 6, 8, (10 listed already), 15 s. 768x1344: 4, 5, 6, 8 s. 768x768: 4 (if still on the list), 8, 10,
15 s. Cells of the spec: 5s, 15s (1344x768), portrait (768x1344), square (768x768); 1344x768 at 4, 6, 8 s are extra rows.
List tuples: `(seconds, width, height, 8, low_w, low_h, 3)`, low sizes 896x512, 512x896, 512x512.

## Design

- Commits, one per shape, stacked in job order on the ltx-rt tip: 5 s, 15 s, portrait, square, extras (16:9 4/6/8 s).
  The coordinator's small yuv420-gate test (follow-up 15719) rides in the first.
- Every device job runs on the top of that stack (all shapes listed) and renders both arms per seed from the same
  noise: 2o is step 2's read and the twin, 2p is step 3's rows. A shape whose 2o clips show no ramp gets its commit
  dropped (then the landed head differs from the tested one by that dropped list entry; say so).
- A shape lands the minute its rows pass (push the stack up to its commit), then `landed:` note and note to sulphur.
- Until task 1519's verdict arrives, a shape lands with both trims as at 10 s.
- Lean cuts 7c711cd14fb4 (task 1505, review 1518) were not on ltx-rt at 10:55 EST: rebase when they are.

## Job plan (written before the first submit)

4 jobs, all on blx04 through its broker (600 s limit, budget 570, preemptable, exit 7 resumes), about 24 box-minutes:
- J1 1344x768 5 s + 15 s (est. 360 s)
- J2 768x1344 4, 5, 6, 8 s (est. 385 s)
- J3 768x768 (4), 8, 10, 15 s (est. 360 s)
- J4 1344x768 4, 6, 8 s (est. 335 s)
Per shape: one untimed warm-up clip, then seeds 42, 43, 44 each as 2o and 2p. Under the 8 jobs / 2 box-hours line,
so no second box. No timing is read from these jobs.

## State

- 11:05 EST: nothing rendered. Next: code commits, job kit in `tt-project/t1520/`, data in
  `/home/smarton/fasth3/data/t1520`, device-lint, chain launch.
- Job form to copy: `tt-project/t1318/run1318.sh` + `tt-project/t1253/drive_t1253.py` (handles sizes and lengths;
  needs arm 2o added). Task 1519's driver is 1344x768 10 s only. Build for the tip:
  `/home/smarton/fasth3/data/builds/1544d8031e07`. Start pictures: `/home/smarton/fasth3/data/t1253/frames/ex4-first-<W>x<H>.png`.
