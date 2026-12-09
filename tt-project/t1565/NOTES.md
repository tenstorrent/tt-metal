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

## Next step
1. `ttp note "FIRST: served f301 difference: ..."` with the four rows.
2. B: tip's test against 7a06b31c9dfe's chroma_ramp.py/policy.py in the worktree (restore after); findings.
3. When pairs1565 ends: table over the JSONs (table1565.py), `FIRST: pairs on 5c9369c8:` note, D's rows and pick,
   note to sulphur (promised by 22:30 EST), result.json; `tp-commit --check`.
