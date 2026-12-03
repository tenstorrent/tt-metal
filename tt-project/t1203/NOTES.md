# task #1203 notes (times PST; rewritten 00:55 PST 12-03, LightX2V reading added 01:12 PST)

Scope (coordinator's steers of 23:41 12-02 and 00:46 12-03): only the chained test of user msg #2710. Four
first+last-frame clips, 10 s, 1344x768, each from the previous clip's last frame, LightX2V (h3-fast as served) against
h3-10eros (10Eros-Max as served), looking for flashes and shimmer at the joins. Weights belong to task #1204, the
single-clip pair against main to task #1205. no_push: renders, measures, notes only; a fix belongs to #1204/#1205.
Limits: at most 10 blx04 jobs and 90 box-minutes in all, 600 s preemptable, never 1200; h3-10eros clips only as this
test's comparison arm; no other variant clip. Do not put the TTP_NO_DEVICE check back into t1203/blx04-submit.sh while
chain1203 or eros1203b may still submit (update of 00:46 PST).

Report folder: X = /home/smarton/fasth3/private/lightx2v-served/chain4
  RULE.txt (written before any clip; sha256 6ba952f6...), CHAIN.txt (how serving chains clips against how this chain
  does), REPORT-0030.txt (state at 00:15 PST, the lost time, the job list), CONCLUSION.txt (written 02:00 PST 12-03,
  run 4438: the task's answer; see "Run 4438" at the end).

## Jobs (blx04 broker)
  371  LightX2V chain, 4 clips, label lxhc      queued 00:13:37 PST   driver: detached `chain1203` (run 4413), after1203.sh
  372  h3-10eros weight leaf, load only (erb)   queued 00:20:36 PST   driver: detached `eros1203b` (run 4426), eros1203b.sh
  377  h3-10eros chain, 4 clips, label erd      queued 00:40:20 PST   same driver
Chain state: t1203/{lx,erb,er}.state, job ids in {lx,erb,er}.ran, logs {lx,erb,er}.log.
Clips: /home/smarton/fasth3/data/t1203/out/<label>/<label>-ex4s-n243-f4-e-s44-k<1..4>.{yuv,json,start.png,rows.npy}.
No chain job was in line before 00:13:38 PST: 16 submits were refused by the TTP_NO_DEVICE line (see REPORT-0030.txt).

## What runs by itself
- after1203.sh (chain1203): LightX2V chain, export X/lx-chain4.mp4, a ttp notify with the path, then t1203/phase2.sh
  (= `fasth3-cpu bash read1203.sh lx`: the join readings of that chain), then leafsum.py, then touches after1203.done.
- eros1203b.sh: leaf job and chain job, export X/er-chain4.mp4, a ttp notify, touches eros1203.done.
- finish1203.sh <give-up epoch> (detached `finish1203`, run 4426, launched 00:56 PST, gives up 04:30 PST; rc
  state/runs/4426/finish1203.rc): waits for both .done files, runs `read1203.sh er` and `read1203.sh cmp`, touches
  finish1203.done.
- measure1203.py passed its test at 00:53 PST (mtest1203.sh on task #1205's clips: every mode ran, stills looked at).
- leaf1203a (the weight compare of step 1) was stopped at 00:52 PST to free this task's one CPU place for the join
  readings: 146 leaf tensors read, all equal to a fresh host merge with stochastic rounding; blocks 4 (ff1, ff2) and 5-9
  were not read. Rows: /home/smarton/fasth3/private/lightx2v-served/leafcheck-fl2v-v1.3.jsonl. Weights are task #1204's.

## Reading the joins
- measure1203.py (modes read, compare, stills, diffvid, export, plot; `--pin` applies serving's frame-0 pin and its
  8-frame hand-off, copied from sulphur ltx_server/h3.py, which my render driver does not apply).
- read1203.sh lx|er|cmp writes into X: read/<arm>-{raw,pin,x264,pin-x264}.{json,txt,npz} (x264 = the rule's reading;
  pin-x264 = what a viewer of the served stream gets), stills/<arm>-<raw|pin>-join<k>.png and -windows.png,
  diff/<arm>-<raw|pin>-join<k>-diff-slow4x.mp4, <arm>-chain4.mp4, <arm>-chain4-pin.mp4, TABLE.txt, joins-*.png.
- mtest1203.sh: tries every mode on task #1205's two clips; outputs /home/smarton/fasth3/data/t1203/mtest/.
- All CPU batches through harness/bin/fasth3-cpu (one at a time per task; a second one waits for the first).

## LightX2V chain alone (read 01:10 PST 12-03, run 4431; job 371 ran 00:54:41-00:59:23 PST, 282 s)
- Flashes: none in any reading (no frame 3.0 grey levels off its neighbours, joins or inside).
- Join as rendered (no pin): clip k+1's frame 0 is 1.0-1.8 grey levels darker than clip k's last frame; join change
  2.0-2.1x the inside median (raw), 2.3-2.8x (x264); 8-frame brightness step -0.5 to -0.8. With serving's frame-0 pin
  (pin-x264): 0.72/0.83/0.83x, step +0.05 to +0.08: a clean join, luma sinks about 1 level over the new clip's first 8
  frames.
- Static shimmer: 'leaves' window in the first 24 frames of a clip 0.30-0.51 (x264) against 0.17-0.18 for the rest;
  24 after / 24 before a join: leaves 4.4, 2.7, 2.0, sign text 1.8, 1.5, 1.25. No growth over the chain (clip 4 /
  clip 1 = 1.03), no sharpness decay, drift under about 1.3 levels.
- The look (not judged by RULE.txt, "motion inside a clip"; report it beside the verdict): a pose flip early in the
  clip. Clips 2 and 4 (start = side-on hedgehog, end picture first.jpg) hold the start pose to frame 9, flip the face in
  one frame (9 to 10), body jumps over frames 10-13; frame change d at frames 8..13: clip 2 = 4.19 7.49 5.63 6.10 5.69
  6.64, clip 4 = 2.29 5.42 3.51 3.57 3.21 (inside median about 0.9). Clip 1 morphs the face over frames 0-3 (d 2.98 0.28
  2.73 1.98), clip 3 opens the eyes over frames 0-4 and shuts the mouth at 9 to 10. Tiles X/stills/lx-snap-k<k>-
  hedgehog-f0-15.png. For the h3-10eros arm: `fasth3-cpu bash tt-project/t1203/snap.sh erd er`, then compare the same
  frames and d (X/read/er-raw.npz key d, 243 per clip minus the joins: 972 mean luma, 971 d).
- The served clip's mod-8 near-duplicate pattern is not in these renders (d by frame mod 8 flat over frames 24-241).
- Sent: ttp note (01:10 PST), note for task #1205 (snap, mod 8), `ttp obligation progress o463`.
- At 01:08 PST job 377 (h3-10eros chain) was 1st in line behind another project's job 375 (25 min, began 01:05:36).

## Next (the run that wakes on the .done files)
1. Look at X/stills and X/diff for both arms (crops and difference videos first, numbers after), read X/TABLE.txt.
2. Write X/CONCLUSION.txt: per chain and join: flash yes/no, brightness step, shimmer growth over the four clips,
   sharpness decay; the verdict line of RULE.txt; playable paths; what was not checked; the lost time; each job's id,
   start and end in PST (tt-device-mcp status RECENT, the chain logs).
3. One `ttp notify` (normal) with the paths; notes to tasks #1204 and #1205 if LightX2V is worse;
   `ttp obligation receipt o463 "<evidence>"`; hand off done with no_push.
4. Only if jobs are left inside 10 jobs / 90 box-minutes: the LightX2V chain on tt-metal main (built tree ef845e9eb28a
   under /home/smarton/fasth3/data/t1186, read-only; check its commit first).

## Run 4435 (01:15-01:25 PST 12-03): an early wake, job 377 still in line
- At 01:16 PST blx04 job 375 (another project's, 25 min, began 01:05:36 PST) was running, job 377 next. Nothing to read.
- Added the model-free tail: post1203.sh (detached `post1203`, run 4435, rc state/runs/4435/post1203.rc; gives up
  04:30 PST) waits for finish1203.done, then snap.sh erd er (hedgehog tiles of frames 0-15, h3-10eros arm),
  flip1203.py > X/read/flip.txt (frame change of frames 0-15 per clip, both arms, raw and pin-x264; transitions over 3x
  the inside median; leaves flicker first 24 against the rest; change by frame number mod 8), and t1203/jobs.txt (the
  broker rows of jobs 371, 372, 377). Touches post1203.done.
- LightX2V rows of flip.txt already seen: clip 2 has 15 of its first 24 transitions over 3x the inside median (max 7.49
  at frame 9>10 = 9.2x), clip 4 has 14 (max 6.76 at 21>22 = 9.5x), clip 1 has 2, clip 3 has 5. Near-duplicate frames
  (d 0.2-0.3) inside the first 16 frames of clips 1 and 3 (1>2, 6>7, 10>11, 14>15).
- Job times so far (PST): 371 queued 00:13:37, ran 00:54:41-00:59:23 (282 s); 372 queued 00:20:36, ran
  00:59:26-01:03:52 (266 s); 377 queued 00:40:20.
- The wake after it: steps 1-3 of "Next" above; X/read/flip.txt and the er-snap tiles are then already there.

## Run 4438 (01:42-02:10 PST 12-03): both chains read, CONCLUSION.txt written, task done (no_push)
- Job 377 (h3-10eros chain) ran 01:35:58-01:38:56 PST (178 s), exit 0. 3 jobs, 12.1 box-minutes in all. No device job
  in this run; step 4 of "Next" (a chain on tt-metal main) was not run: the urgent order asked only for this pair.
- Verdict by RULE.txt: no difference at the joins. No flash in either arm. Where the arms differ at a join h3-10eros
  is the worse one: first frame 3.0-3.9 grey levels under the previous last frame as rendered (LightX2V 1.2-1.6); with
  serving's pin it sinks 2.0-4.8 levels over the next 8 frames (LightX2V 0.5-1.1); static flicker about 1.5x
  LightX2V's on lossless full-resolution frames. LightX2V's own: sharpness 1.44, 1.60, 1.68, 1.96x the first picture
  at frame 120 over the four clips; near-repeated frames early in clips 1 and 3; the early face turn in clips 2 and 4
  (h3-10eros makes the same turn at frame 8>9, softer).
- Misses of the measure, said in CONCLUSION.txt, RULE.txt not touched: `compare` prints 'A worse' on the pin reading
  (0.0 against 0.0) and on pin-x264 (ratio 0.7-0.8 against 0.5 although both are under 1 and the absolute join change
  is equal); the x264 "24 after / 24 before" ratio of LightX2V's leaves (4.4, 2.7, 2.0) is mostly the encoder's low
  floor: lossless it is 1.29, 1.39, 1.07.
- New scripts (all through fasth3-cpu with python_env/bin/python; system python3 has no numpy):
  look1203.sh (difference tiles at the joins, both arms: X/stills/cmp-<raw|pin>-join<k>-difftile.png),
  look1203b.sh (window sheets cut from the x264 difference videos; carry the encoder's 4-frame pattern),
  look1203c.py OUT [--pin] (lossless window sheets and X/read/windows-lossless.txt),
  cad1203.py (flicker by frame mod 8 from the 336x192 readings: X/read/cadence.txt),
  cad1203b.py (the same at full resolution from the lossless frames: X/read/cadence-fullres.txt).
  Also X/read/luma-at-joins.txt (mean luma around each join, raw, pin, pin-x264) and t1203/jobs.txt (broker rows).
- Serving's pin, read only: sulphur ltx_server/h3.py:1083-1112 `pin_first_frame`, called at h3.py:1466 (stream) and
  h3.py:1528-1533; every H3 job with a start picture, every mode; skipped only by a test job's `test_pin`.
- t1203/blx04-submit.sh still has no TTP_NO_DEVICE check: at 01:50 PST `ttp task FastH3 show 1203` listed no blx04
  resource and this run's env had TTP_NO_DEVICE=1, so by the 00:46 PST update the check stays out. No detached chain
  of this task is left that could submit (chain1203, eros1203b, finish1203 and post1203 have all ended).
- Sent: ttp note (finding and paths), note for task #1205 (4-frame pulses, no mod-8 phase, near-repeated frames),
  one normal ttp notify, `ttp obligation receipt o463`.
- Not checked: sound, a chain on tt-metal main, a chain through a front door, a start frame decoded from the x264
  stream, serving's stream filter on these clips (a CPU task of the coordinator's has the paths), which part of
  h3-10eros's darker start and flicker is its LoFi matmuls (no A/B allowed here).
