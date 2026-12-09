# t1565 notes (run 5942, started 21:15 EST 12-08)

Task: ErosMax colour trims on ltx-rt 5c9369c8e26e. Cells: pairs-on-tip, commit-read, export-cause, layer-options.
Coordinator update 21:20 EST (wins over the spec): C = test the server's export hold as the cause (CPU only, no
blx04 job); D = which layer owns ErosMax colour. no_push: read and measure only.

## Done
- Worktree `tt-project/worktrees/t1565` detached at 5c9369c8e26e.
- Trim test on the tip passed (1 passed, 6.59 s):
  `test_decode_order_minimax_h3.py::test_a_listed_two_pass_start_picture_clip_is_held_at_the_colour_of_its_first_frame`
  (run from the worktree with FASTH3_TREE_COMPARISON, PYTHONPATH = harness/checks:harness/checks/subproc,
  `--noconftest -p fasth3_ltx_unit_fixtures -p fasth3_h3_device_stubs`, through fasth3-cpu).
- Step 0 note to sulphur: id c2514df5ca586713 (21:23 EST): do not serve export hold + model trim together until
  our rows are in (promised by 22:30 EST); asked which boxes run the export hold and at which ltx-server commit.
- Server export read (read-only) at `/home/smarton/sulphur/ltx-server` ref github/main 2940cbbdd,
  `ltx_server/h3.py`: ToneHold (constants 1620-1650, class about 1675-1765), StartFix about 1855-1892,
  pin_first_frame about 2143-2179. ErosMax modes are in TONE_HOLD_MODES. Chain on a start-picture job:
  model trim (in the pipeline) -> ToneHold chroma gain (cap 0.15, measured frame 0 against the picture times the
  calm drift of frames 1-16) [+ band hold when pinned and no last picture] -> frame 0 replaced by the picture
  (not on stream clips). h3.py has no CHROMA_RAMP/CHROMA_PICTURE string: the server sends no trim off switch.
- The picture-match rule of 5c9369c8e26e measures the pipeline's own decoded frame 0, before the export: it cannot
  see the export's gain.

## Inputs
- Nine cells x 3 seeds: `/home/smarton/fasth3/data/t1520/out/v1t/v1t-ex4s-<sec>-<WxH>-f8-2o-s<seed>.yuv` (off) and
  `-2p-` (on, 1520's trees). 10 s 1344x768: `/home/smarton/fasth3/data/t1482/out/v1th/v1th-ex4s-10-f8-2r-s<seed>.yuv`
  (as decoded, tree b531da7f5201 before the trim). Pictures `/home/smarton/fasth3/data/t1520/frames/ex4-first-*.png`.

## Scripts
- `recompute1565.py`: replays old (7a06b31c9dfe) and new (5c9369c8e26e) chroma_ramp and the server's ToneHold +
  pin on saved frames; one JSON per pair in `/home/smarton/fasth3/private/erosmax-colour/t1565/rows/`.
- `run1565.sh`: all 30 pairs, s44 10 s 1344x768 first; resumable.

## Results (run 5942)
- C, cause found (CPU only, no blx04 job). Hedgehog ex4 s44 10 s 1344x768 (blx04 frames of job 994, tree
  b531da7f5201), colour/picture at frames 0, 8, 24, 120, 242:
  - trim off, export off: 1.057 1.100 1.098 1.112 1.115
  - trim off, export on (pinned start-picture form): 1.000 0.996 0.994 1.006 1.008
  - 7a06b31c9dfe trim + export: 1.000 0.967 0.967 0.983 0.985
  - 5c9369c8e26e trim + export: 1.000 0.969 0.969 0.986 0.986
  - trim only: old 1.000 0.999 0.998 1.011 1.013; new 1.000 1.000 0.999 1.012 1.014
  - stream form of the export (gain only, no pin, no band hold): off 0.997 1.001 0.991 1.004 1.007; old and new
    equal to trim only (the export's gain is applied only when it differs from 1 by 0.005 or more).
  f301's 0.966 (trim on) against 0.994 (trim off) is reproduced: 0.967-0.969 against 0.994-0.996.
- The stacking is from the export's band hold (ToneHold match=True: pinned start-picture jobs with no last
  picture), not its chroma gain: after the model trim cgain is 0.995-1.004 and never applied; the band hold then
  subtracts per-band Cb/Cr offsets (Cb about -0.8..-0.94, Cr -0.3..-0.5) and the mean drops about 3%.
- The match rule of 5c9369c8e26e did not fire on our frames (trim log empty; picture gain 0.946): the trim runs,
  the band hold stacks. It reads the pipeline's own frame 0, never the export.
- Sheet looked at: `/home/smarton/fasth3/private/erosmax-colour/t1565/fourway-ex4s-10-1344x768-s44.png`: off maps
  red (above the picture), off+exp near grey, old+exp and new+exp bluish over the still background: same as rows.
- Detached run `pairs1565` (21:31 EST) does the other 29 pairs; rows in
  `/home/smarton/fasth3/private/erosmax-colour/t1565/rows/*.json`; log `tt-project/state/runs/5942/pairs1565.log`.

- `FIRST: served f301 difference:` note sent (about 21:30 EST) with the four rows.
- B done. Tip's test with 7a06b31c9dfe's chroma_ramp.py + policy.py: 1 failed at line 337 (match case, log
  'picture gain 1.0000 is outside 0.9 to 0.99; left out'); tip with only the floor lines removed: 1 failed at
  line 355 (hump case, 0.9558823 > 0.995). Both parts of the change are covered. Worktree restored, clean.
  Findings: (1) test fails without each part; (2) the commit's stated cause (running peak over a hump gave f301's
  0.966) is not what our replay shows: old trim alone reads 0.999/0.998 at frames 8/24, 0.967 only with the
  export's band hold on top, and the commit moves that to 0.969; f301's own decoded frames not measured by us;
  (3) the match rule reads decoded frame 0 before export and pin, so it cannot see the export; on blx04 frames
  picture gain is 0.946 and it does not fire; (4) the match return comes before the frame-0-relative ramp trim: a
  clip whose frame 0 matches the picture and then rises stays as decoded; (5) the floor's `if picture_gain >= low`
  also acts above 1.010 although the log says 'left out': not logged, not tested; (6) floors use raw per-frame
  magnitudes, gains the smoothed running peak, and frame 8's floor sets every later frame's gain; (7) an unrelated
  LTX test-file fix is bundled; (8) the policy comment cites #9705's f301 numbers as its premise.
- pairs1565 ended 21:40 EST: 30 of 30 JSONs, 0 FAILED.
- diag1565.py (s44 10 s wide, first 25 frames): over all pixels the trimmed frame and the export-gained frame are
  nearly the same (frame 8 counted dCb -0.520 against -0.466, dCr +0.090 against +0.092), yet the band hold's
  offsets after the trim are Cb -0.80..-0.94, Cr -0.37..-0.53 against Cb -0.30..-0.57, Cr 0..+0.54.
- Hypothesis, NOT yet checked: the band hold samples chroma at stride 2 (TONE_MATCH_STRIDE), which meets only
  cells (0,0),(0,2),(2,0),(2,2) of the trim's 4x4 ordered dither = levels 0,2,3,1 of 16 (mean 0.125, not 0.5), so
  the sampled trimmed chroma reads about 0.375 low in Cb and Cr; the hold adds that to every pixel, which on this
  green scene (Cb -15, Cr -2.4) takes about 3% off the magnitude. Check: mean (trim - gain) chroma at [::2, ::2]
  against all pixels on frame 8.

- table1565.py over the 30 JSONs (`/home/smarton/fasth3/private/erosmax-colour/t1565/table.txt`): 7 cells
  unchanged (six 1344x768 cells and 15 s 768x768: old = new to 0.001 at the read frames), 3 changed (4, 8, 10 s at
  768x768; 5 of their 9 pairs; +0.002 to +0.015 from frame 8 on, always more colour kept; largest 8 s s44: old
  1.000 0.986 0.968 0.929 0.969, new 1.000 1.000 0.983 0.943 0.983). In those cells both trims log 'ramp kept'
  (no rise by frame 8); the new floor lifts frame 8 to the picture and later frames take frame 8's gain. The
  match rule fired on none of the 30 pairs (decoded frame 0 reads 1.046-1.063 above the picture). The 27 stored
  'on' clips equal the old replay byte for byte. `FIRST: pairs on 5c9369c8:` note sent 21:43 EST.
- check1565.py (hypothesis CONFIRMED, s44 10 s wide, frames 0, 8, 24, 39): new+exp with the band hold's stride 2:
  1.000 0.9686 0.9686 0.9746; with stride 1: 1.000 0.9942 0.9928 0.9993; off+exp 1.000 0.9965 0.9943 1.0004.
  Trimmed frame 8 mean Cb, Cr minus picture: all pixels -0.376, +0.045; at [::2, ::2] -0.830, -0.340. Sheet
  `trims-ex4s-8-768x768-s44.png` (off, old, new) looked at: agrees; by frame 120 the camera has moved.
- The off switch is read from os.environ at each job's decode (pipeline_minimax_h3.py:4562, policy.py:539), so a
  per-request key works if serving sets it in the process environment for the job (h3.py:710-718 does that).
- Coordinator update 21:43 EST: urgent note to sulphur with the four rows and the interim setting: SENT 21:46 EST
  (text in `tt-project/state/runs/5942/note-sulphur-2.txt`, queued id 2b17618408feab2f). Then crops for seeds 42,
  43 of 10 s wide, one square, one 15 s wide before the pick: detached `sheets1565` (sheets1565.sh) writes
  `/home/smarton/fasth3/private/erosmax-colour/t1565/fourway-<name>.png` and `rows-sheets/<name>.json`;
  rc file `tt-project/state/runs/5942/sheets1565.rc`.
- D, pick so far: (2) the export hold owns ErosMax colour on served jobs, model trim off there
  (MINIMAX_H3_CHROMA_RAMP_TRIM=0 per request or at load). Rows off+exp level (wide frame 8 0.987-1.003, frame 24
  0.984-1.001); new+exp 0.964-0.984 / 0.957-0.982: 5c9369c8e26e does not keep the layers from stacking. Stream
  clips: new+hold = new, nothing stacks. Follow-ups to name: our dither unbiased under stride-2 sampling; a
  default or a rule that sees the export (coordinator queues it); reviewer findings 4, 5, 7 for the commit's owner.

- sheets1565 ended 21:49 EST (SHEETS DONE 5). Extra rows asked by the 21:43 update (colour/picture at frames 0,
  8, 24, 120, last; JSONs in `/home/smarton/fasth3/private/erosmax-colour/t1565/rows-sheets/`):
  - 10 s 1344x768 s42: off 1.053 1.111 1.102 1.112 1.118; off+exp 1.000 1.000 0.995 0.995 0.993; new+exp 1.000
    0.964 0.957 0.967 0.972; new (= new+hold) 1.000 1.001 0.993 1.002 1.007; off+hold 0.995 1.001 0.995 1.003 1.009
  - 10 s 1344x768 s43: off 1.057 1.111 1.109 1.110 1.118; off+exp 1.000 1.000 0.993 0.993 1.000; new+exp 1.000
    0.969 0.969 0.970 0.974; new 1.000 1.000 0.999 0.999 1.006; off+hold 0.997 1.000 0.992 0.992 0.999
  - 8 s 768x768 s44 (last 191): off 1.053 1.037 1.019 0.978 1.020; off+exp 1.000 0.983 0.962 0.884 0.953; new+exp
    1.000 0.957 0.940 0.879 0.951; new 1.000 1.000 0.983 0.943 0.983; off+hold 0.993 0.985 0.965 0.931 0.974
  - 15 s 1344x768 s43 (last 361): off 1.053 1.090 1.104 1.095 1.099; off+exp 1.000 0.987 0.991 0.982 0.973;
    old+exp 1.000 0.970 0.977 0.968 0.970; new+exp 1.000 0.974 0.977 0.968 0.970; new 1.000 1.000 1.013 1.005
    1.008; off+hold 0.995 1.003 1.007 0.998 1.001
- Sheets looked at (run 5942): `fourway-ex4s-10-1344x768-s42.png`: off map red over the still background, off+exp
  near grey, old+exp and new+exp bluish over the whole still background at frames 8, 24, 120, 242: agrees with the
  rows. `fourway-ex4s-8-768x768-s44.png`: the camera pans from the start (the sign is already shifted at frame 8,
  gone by frame 120), so the maps show scene change from frame 24 on; only frame 8 compares with the picture
  (off mixed, off+exp slightly blue, old+exp/new+exp bluer: agrees with 1.037, 0.983, 0.942, 0.957).
  `fourway-ex4s-10-1344x768-s43.png`: off red over the still background at frames 8, 24, 120, 242, off+exp near
  grey with a faint blue tint, old+exp and new+exp evenly bluish over the whole still background: agrees with the
  rows (1.111 / 1.000 / 0.969). `fourway-ex4s-15-1344x768-s43.png`: off red at frames 8 and 24, off+exp slightly
  bluish (0.987, 0.991), old+exp and new+exp bluer (0.970-0.977); by frame 120 the camera has shifted a little,
  by frame 361 it has zoomed in, so the last frame does not compare with the picture.
  All five four-way sheets agree with their rows.

## Pick (step D, run 5942; same as note 2b17618408feab2f to sulphur, so no second note)
- (2) The server's export hold owns ErosMax colour on served start-picture jobs outside a stream; the model trim
  is off there (`MINIMAX_H3_CHROMA_RAMP_TRIM=0`, per request or at load). Export alone at frames 8 / 24:
  0.987-1.003 / 0.984-1.001 on the six wide cells x three seeds; it covers every length and size.
- (1) Model trim only: level on wide (1.000-1.001 / 0.993-1.013) but needs a server change to skip its hold for the
  listed cells, and unlisted cells still need the export. Not the simplest.
- (3) Both on 5c9369c8e26e: 0.964-0.984 / 0.957-0.982 on wide, 0.953-0.989 at frame 8 on square: under 0.98.
  5c9369c8e26e does not keep the layers from stacking (its match rule reads the pipeline's own frame 0, cannot
  see the export, fired on none of 30 pairs).
- Safe to roll on a box with the export hold on: no worse and no better than 7a06b31c9dfe there (about 3% under
  the picture on start-picture jobs outside a stream unless the trim is switched off); stream clips level either way.
- Serving changes: send `MINIMAX_H3_CHROMA_RAMP_TRIM=0` with ErosMax two-pass start-picture jobs outside a stream
  where the export hold is on. ltx-rt changes: nothing now; later either our dither made unbiased under stride-2
  sampling or a default / request key by which serving says the export holds colour (follow-ups, coordinator queues).
- Not known: f301's own decoded frames (export off); no served clip re-rendered; which boxes and which ltx-server
  commit run the export hold (asked twice, no reply seen); the off switch read from code, not run on a serving box;
  one scene (hedgehog ex4), seeds 42-44; later frames of the square clips and the last frame of the 15 s clip show
  a moved camera; the replay is of ltx-server 2940cbbdd's export on CPU, not the served encoder output.

## Next step
None: handed off in run 5942 (result.json). Follow-ups are in the hand-off.
