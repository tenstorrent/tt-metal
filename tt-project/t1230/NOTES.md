# task #1230 notes (LCM against Euler on blx04, user msg 2779, obligation o474)

Read this first on a wake. Do not redo finished work.

## State (06:52 PST 12-03)

- Rule written first: `RULE.txt` (commit 7bc37c10ea9b). Never rewrite it.
- Scripts committed in e586a764cefb and after: `prep1230.sh drive_t1230.py run1230.sh blx04-submit.sh chain1230.sh
  all1230.sh post1230.sh safe1230.py sheet1230.py rows1230.py pairs1230.py`.
- Leg a `c1230a` label `v1t`: DONE. blx04 job 430 ended 06:36 PST, 8 clips kept (ErosMax start picture 8, 4, 6
  forwards and the first+last 4-forward pair, Euler and LCM), post step ended 06:40 PST. Rows read and stills looked at.
- Leg r `c1230r` label `v1tref` (ref2va, one plain reference picture, 4 forwards, Euler then LCM): blx04 job 433,
  submitted 06:40 PST, waited behind quad's job 432. The detached `all1230` chain (run 4487) drives it and runs
  `post1230.sh v1tref` after it.
- Leg m `c1230m` label `v1tm025` (Mystic 8 forwards, Euler then LCM): blx04 job 436, submitted 06:49 PST by its own
  detached driver (`ttp detach c1230m`, run 4487) so that it took its place in the broker's line at once (behind
  FastH3 jobs 434 of task #1227 and 435 of task #1200, already queued). `chain1230.sh` now lets one driver a chain
  run: when `all1230.sh` reaches leg m it waits for that driver, then runs `post1230.sh v1tm025` and touches the marker.
- Notes to sulphur sent: cb1ea6862cb55143 (first+last at 4 forwards safe; times; the reference answer promised),
  3169e2c4c160bc25 (the ErosMax start-picture rows; the Mystic row promised).
- Notifies queued in run 4487: two 'LCM rows:' (kept Euler clips; leg a). No 'LCM blocked:'.

## Verdicts so far (leg a; RULE.txt; stills looked at)

- First+last frames, 4 forwards, LCM: SAFE by all five points. Frame 0 offset -6.5 (Euler -6.8), detail 0.81 (0.83);
  last frame offset -5.4 (-5.9), detail 0.79 (0.75); no dark stretch; largest step from the neighbours' mean 0.59
  (0.61); flicker 0.64 against 0.65. One clip, one seed, one non-stream first+last job: joins of a stream not tested.
- Start picture, darkening: by the rule's figures LCM is nearer the picture after frame 0 at 8 forwards (by 1.0,
  1.1, 2.1 levels at frames 8, 24, 120) and at 6 (0.7, 1.0, 1.6), not at 4 (-0.2, +0.2, +0.5). The stills show no
  brightness difference between the rows, and both samplers sit 5 to 7 levels under the picture from frame 0 on:
  so no claim of a visible fix, only the figures. ComfyUI's own LCM 8-forward run sits about -5.5 too (task #1231).
- Blur: not removed at 8, 6 or 4 forwards (never 0.94 at all three frames, never 5% above Euler at all three).
- Flicker: more than Euler by the rule at 8, 6 and 4 forwards (still pixels 1.11x, 1.15x, 1.16x; sign text 1.47x,
  1.39x, 1.30x). Measured only.
- 4 forwards, frame 120: the scene's sign cross-fades to a new text (Euler near frame 108 to 120, garbled; LCM near
  frame 132, readable): `stills/look/f4-eu-sign.png`, `f4-lcm-sign.png`.
- Time (job 430, never the job's first clip): a forward 1.92 to 1.98 s under LCM against 1.83 to 1.89 s under Euler;
  4 forwards 9.64 against 9.40 s a clip, 6 forwards 13.54 against 13.34 s. Reconcile at 4 forwards: Euler steps 7.52 +
  encoder 0.02 + start-picture encode 0.09 + audio 0.38 + decode 1.28 = 9.29, render 9.40, 0.10 s between stages
  unnamed; LCM steps 7.77 + 0.02 + 0.09 + 0.37 + 1.29 = 9.54, render 9.64, 0.10 s unnamed. First LCM clip after
  Euler clips: 0 program cache misses, first step 2.06 s (Euler 2.03 to 2.04): no recompile. blx04 runs the denoise
  untraced (trace captures 0 in every clip), so "drops warm traces" is answered from code only: the forward call is
  the same under both samplers and no trace release names the sampler.

## Where things are

- Records and lossless frames: `/home/smarton/fasth3/data/t1230/out/<label>/` (`<name>.json`, `.yuv`, `.error`,
  `renders.jsonl`, `run.log`).
- For people: `/home/smarton/fasth3/private/lcm-erosmax/` (`clips/`, `pairs/`, `stills/`, `rows/`, `step0/`).
  `rows/rows-<label>.txt` is the full table with the checks (equal start noise, times, trace captures).
- Text pairs of task #1039 measured again for the coordinator's point 3: `rows/textpairs.jsonl`.

## Next step on a wake

1. `tail tt-project/t1230/all1230.log`; `tt-device-mcp status`.
2. Leg r posted (`c1230r: post ended`): read `rows/rows-v1tref.txt`, LOOK at `stills/v1tref-*.png` and `.crop.png`,
   judge by RULE.txt (ii) (for a plain reference picture point 1 is reported, not required) and send the answer to
   sulphur at once (`ttp note --to sulphur`, ends `[Authored by AI]`).
3. Leg m posted (`c1230m: post ended`): read `rows/rows-v1tm025.txt`, look at its stills, judge by RULE.txt (i),
   send the Mystic row to sulphur.
4. A `.error` file or a stopped job: quote the last 20 log lines and the first error line.
5. `ttp obligation progress o474 "<evidence>"` every 2 h (last 06:47 PST); `receipt` once all rows are out and checked.
6. The marker `/home/smarton/fasth3/private/urgent-2779-rows-out` is touched by `all1230.sh` at its end; touch it
   at the last hand-off in any case.
7. tp-commit the changed files of this folder from the project root; write result.json (R, S, T, P, X).
