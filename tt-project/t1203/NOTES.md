# task #1203 notes (times PST; rewritten 00:55 PST 12-03)

Scope (coordinator's steers of 23:41 12-02 and 00:46 12-03): only the chained test of user msg #2710. Four
first+last-frame clips, 10 s, 1344x768, each from the previous clip's last frame, LightX2V (h3-fast as served) against
h3-10eros (10Eros-Max as served), looking for flashes and shimmer at the joins. Weights belong to task #1204, the
single-clip pair against main to task #1205. no_push: renders, measures, notes only; a fix belongs to #1204/#1205.
Limits: at most 10 blx04 jobs and 90 box-minutes in all, 600 s preemptable, never 1200; h3-10eros clips only as this
test's comparison arm; no other variant clip. Do not put the TTP_NO_DEVICE check back into t1203/blx04-submit.sh while
chain1203 or eros1203b may still submit (update of 00:46 PST).

Report folder: X = /home/smarton/fasth3/private/lightx2v-served/chain4
  RULE.txt (written before any clip; sha256 6ba952f6...), CHAIN.txt (how serving chains clips against how this chain
  does), REPORT-0030.txt (state at 00:15 PST, the lost time, the job list), CONCLUSION.txt (to write).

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

## Next (the run that wakes on the .done files)
1. Look at X/stills and X/diff for both arms (crops and difference videos first, numbers after), read X/TABLE.txt.
2. Write X/CONCLUSION.txt: per chain and join: flash yes/no, brightness step, shimmer growth over the four clips,
   sharpness decay; the verdict line of RULE.txt; playable paths; what was not checked; the lost time; each job's id,
   start and end in PST (tt-device-mcp status RECENT, the chain logs).
3. One `ttp notify` (normal) with the paths; notes to tasks #1204 and #1205 if LightX2V is worse;
   `ttp obligation receipt o463 "<evidence>"`; hand off done with no_push.
4. Only if jobs are left inside 10 jobs / 90 box-minutes: the LightX2V chain on tt-metal main (built tree ef845e9eb28a
   under /home/smarton/fasth3/data/t1186, read-only; check its commit first).
