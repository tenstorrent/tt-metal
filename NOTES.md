# t1253 working notes (read this first after a compact; do not re-read sources)

Run dir: /home/smarton/fasth3/tt-metal/tt-project/state/runs/4590. Base 51a4e808fa4c (ltx-rt tip at spec time).
Promise: stage 1 on ltx-rt with blx04 rows by 18:00 PST 12-03; `late:` note at 15:30 PST if device job not through.
Notes at least every 2 h (D: note 12:06 PST). o479 progress every 2 h with evidence.

## Design (done, D: note sent 12:06 PST)
- Upscaler: pad low-res latent in time to next multiple of 8 frames (repeat last frame, <= 7, all on last mesh
  column), zero pad frames' normed features before each temporal conv (keep mask through the frame GroupNorm),
  crop after. chip_shapes no longer raises for frames; still raises ValueError for target rows % 4.
- Fallback (pipeline): _lowres_stage returns None + one log line
  "low-res first stage does not run for {T} latent frames at {W}x{H}: {reason}; one pass at full size";
  _denoise_and_decode drops refine when LOWRES_STEPS env > 0 and first pass did not run.
  Reasons: "{scale} of this size is not a smaller one on the patch grid" (4:3, 3:4),
  "the target's 42 latent rows do not split over the mesh's 4 rows" (21:9),
  "its reference rows have no low-res form", "its N forwards leave none of the request's M for full size" (warm-up too).
- Shapes: 16:9 48x84, 1:1 48x48, 9:16 84x48 run at every length 4-15 s; 21:9 42x96, 4:3 48x64, 3:4 64x48 fall back.

## State
- [x] code + tests committed: 68ead95632ea (5 files, +149 -36). Commit needs `SKIP=check-models-do-not-import-tests`
  (that hook fails on models/tt_dit/tools/diffvae_bench.py:756, same on base; not ours).
- [x] CPU tests on head: both files, 89 passed (state/runs/4590/out/clip-2.log). Wrapper: /tmp/t1253_cpu.sh <tree> <pytest args>
  (task 1140's build worktree t1140-land on PYTHONPATH/LD_LIBRARY_PATH, python_env, TTP_NO_DEVICE=1).
- [x] new tests on base sources (51a4e808fa4c's 3 source files under the head's tests): upscaler file: ImportError
  pad_frames (collection error); lowres file -k "recipe_runs_at_every_length or cannot_run_renders_one_pass": 8 failed
  (ValueError "37 frames and the target's 84 rows do not split over a 4x8 mesh"; old line "8 low-res first steps do not
  apply to this request: all at full resolution"). Log: state/runs/4590/out/clip-3.log and the next clip log.
- [ ] device job stage 1 (copies of t1236 scripts in tt-project/t1253/), LINE: note
- [ ] measure, TABLE-SHAPES.txt, review, land, notes
