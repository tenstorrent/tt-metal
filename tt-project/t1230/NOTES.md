# task #1230 notes (LCM against Euler on blx04, user msg 2779, obligation o474)

Read this first on a wake. Do not redo finished work.

## State (07:20 PST 12-03)

- Rule written first: `RULE.txt` (commit 7bc37c10ea9b). Never rewrite it.
- Scripts committed in e586a764cefb and after: `prep1230.sh drive_t1230.py run1230.sh blx04-submit.sh chain1230.sh
  all1230.sh post1230.sh safe1230.py sheet1230.py rows1230.py pairs1230.py`.
- The user's message id 2802 (06:28 PST): the LCM order is no longer urgent, a low-priority record. `post1230.sh`
  sends no notify any more (run 4514); ONE `ttp notify --severity low` goes out from the worker when the rows are in
  (not sent yet). Jobs in line stay in line; no further submit unless no other FastH3 job waits; a cell not run by
  about 09:00 PST is handed off 'not run'.
- Leg a `c1230a` label `v1t`: DONE. blx04 job 430 ended 06:36 PST (225.8 s), 8 clips kept, rows read, stills looked at.
- Leg r `c1230r` label `v1tref`: DONE. blx04 job 433 ended 07:06 PST (154.1 s), 2 clips kept, post ended 07:08 PST,
  rows read, stills looked at, verdict below, answer sent to sulphur (note 3745de0bdbe07d3c, 07:11 PST).
- Leg m `c1230m` label `v1tm025` (Mystic 8 forwards, Euler then LCM): blx04 job 436, submitted 06:49 PST by its own
  detached driver (`ttp detach c1230m`, run 4487). At 07:09 PST second in line behind FastH3 jobs 434 (task #1227,
  running) and 435 (task #1200). The detached `all1230` chain (run 4487) waits for that driver, then runs
  `post1230.sh v1tm025`, touches the marker and writes `all legs ended` to `all1230.log`.
- Notes to sulphur sent: cb1ea6862cb55143 (first+last at 4 forwards safe; times), 3169e2c4c160bc25 (the ErosMax
  start-picture rows), 3745de0bdbe07d3c (the reference answer). The Mystic row is still promised.
- `MESSAGE-draft.md`: the chat answer (R, S, T, P, X) as it stands without Mystic; fill the two Mystic rows, the
  Mystic line of S and X, then it is result.json's `message`.
- Obligation o474: progress last recorded 07:12 PST; receipt not yet.

## Verdicts so far (legs a and r; RULE.txt; stills looked at)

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

- Reference (ref2va, one plain reference picture), 4 forwards, LCM (job 433): SAFE by RULE.txt (ii). Point 1 is
  reported, not required, for a plain reference: LCM minus Euler mean luma -2.6, -2.8, -2.5, -2.7 grey levels at frames
  0, 8, 24, 120 (frame 0: 114.0 against 111.3); detail 1.04 0.91 0.94 0.97 against Euler's 1.04 0.86 0.77 0.87. No dark
  stretch; largest step from the neighbours' mean 0.50 (Euler 0.65); flicker 0.51 against 0.52 (0.97x); stills: both
  clips carry both characters into a new shop scene, nothing wrong. Held to the 2-level line of anchored frames the
  luma would fail by 0.6: said so in the note. Time: Euler was the job's first clip (warm-up), steady step 1.814 s;
  LCM steps 2.336, 1.983, 1.993, 1.851 s, render 10.44 s, 0 program cache misses, no warnings; host load1 37 to 43.
- By the words of RULE.txt (i) the figures of leg a meet "darkening removed" at 8 and 6 forwards (frames 8, 24, 120
  within 2 levels of LCM's own frame 0 and nearer the picture than Euler's) and not at 4. The word is NOT used: the
  stills show no brightness difference and Euler's frames are within 2 levels of its own frame 0 too (at most 1.4), so
  this clip has no drift after the anchor to remove; the 5 to 7 levels are there at frame 0 under both samplers.
- In every LCM clip the last forward (no re-noise after it) takes Euler's time (1.83 to 1.90 s); the others take
  about 0.10 to 0.17 s more. Observation only: no tuning under this order.

## Where things are

- Records and lossless frames: `/home/smarton/fasth3/data/t1230/out/<label>/` (`<name>.json`, `.yuv`, `.error`,
  `renders.jsonl`, `run.log`).
- For people: `/home/smarton/fasth3/private/lcm-erosmax/` (`clips/`, `pairs/`, `stills/`, `rows/`, `step0/`).
  `rows/rows-<label>.txt` is the full table with the checks (equal start noise, times, trace captures).
- Text pairs of task #1039 measured again for the coordinator's point 3: `rows/textpairs.jsonl`.

## Next step on a wake

1. `tail tt-project/t1230/all1230.log`; `tt-device-mcp status`.
2. Leg m posted (`c1230m: post ended`): read `rows/rows-v1tm025.txt`, LOOK at `stills/v1tm025-*.png` and `.crop.png`,
   judge by RULE.txt (i), send the Mystic row to sulphur (`ttp note --to sulphur`, a record, no request, ends
   `[Authored by AI]`), add a `ttp note`.
3. Not run by about 09:00 PST (epoch 1796317200): leave job 436 in line (never pull it), hand the `mystic-8` cell
   off as 'not run: behind other FastH3 jobs in blx04's line, low priority by message id 2802'.
4. A `.error` file or a stopped job: quote the last 20 log lines and the first error line.
5. One `ttp notify --severity low` with the rows (record only). `ttp obligation receipt o474 "<evidence>"`.
6. `touch /home/smarton/fasth3/private/urgent-2779-rows-out` (it exists; a no-op).
7. Fill `MESSAGE-draft.md`; tp-commit the changed files of this folder from the project root
   (`tp-commit --check` lists none of ours); write result.json with `message` = the filled draft, `no_push`
   "renders, rows and notes only", cells v1t-8 v1t-6 v1t-4 fl-4 ref-4 time-traces (and mystic-8 when it ran).
