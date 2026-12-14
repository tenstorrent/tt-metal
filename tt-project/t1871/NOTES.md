# FastH3 task 1871: add the remaining Flash results to the hand-over file (notes only)

## Run 7400, 07:12-07:16 PST 12-14: closing update, all requested final pointers

- Confirmed both hand-over copies were byte-equal before editing; no other task's section was rewritten.
- Task 1792's complete final rows and task 1876's all-50-block result were already present; no duplicate rows added.
- Added update 7: final corrected task-1882 table, task-1890 capture rows, landed voice encode 0ef5cfaa8ead with
  task 1886's main acceptance PASS and shard-edge MISS qualification, landed preset c1386094baad and key
  MINIMAX_H3_AUDIO_T_SHARD=1, plus task 1868's final R2-R4 rows and load qualifications.
- Task 1841 is left to add its own final full-comparison section, per the 07:05 PST coordinator update. This task
  no longer waits for it. Task 1846 remains notes-only off ltx-rt, as already recorded.
- Prepared note8.txt for `ttp note --reply e507442db34a726d`; this worker's outbound-note guard refuses it, so the
  allowed sender must post it. Earlier unsent replies note5.txt, note6.txt and note7.txt also remain prepared.
- No device job, render, code change or push. Final steps: sync tracked copy, tp-commit only own paths, tp-commit
  --check, then hand off done with no_push (notes-only hand-over).

## Run 7398, 07:05-07:09 PST 12-14: already-recorded all-block table; corrected timestamp

- Wake probe names `T-blocks-all.md` and `.rule.json`; both arrived at 05:49-05:50 PST and were added to the hand-over
  at commit 8ce85b1ee8f4 (05:50 PST), with the JSON path in handled.txt. No result is duplicated.
- The hand-over line's `13:50` was UTC; corrected to `05:50` PST, as required by the task's home time zone. No figure
  changed. Both main and tt-project/t1858 copies are synchronized and committed together.
- Task 1841: arm A's forward 1 was saved at 04:20 PST (already recorded); `watch/rows.txt` remains 2 lines. At
  07:06 PST forward 2 is at block 28/50, so its full render, decode and likeness are still out. Task 1846 is still
  notes-only on its own branch (51eee973fb44), no code or device job; not on the current origin/ltx-rt tip
  c1386094baad. Nothing to add for it.
- Added the two all-block sidecar files to handled.txt so the corrected probe stops waking on recorded results.
  No new outbound note is needed for a UTC-to-PST correction of an already delivered table; earlier prepared replies
  remain for the allowed sender, which this worker's guard still refuses.

## Run 7380, 05:47 PST 12-14: false-positive wake; no hand-over change

- The wake named `tt-project/t1883/RULE.txt` and `tt-project/t1883/rows/flicker-fair.txt`. Their measured results
  were already added in update 6 and committed as 8747ddaa4497. Re-read them and checked item a and its update
  header: lossless ours/fp32 1.05x on common still blocks and 1.09x on own stillest, bf16 control 1.01x / 1.02x.
  No duplicate row was added; the shared file and the tracked t1858 copy remain byte-equal and unmodified.
- Cause: the probe watched paths containing `..` while handled.txt holds normalized paths, so `grep -xF` could not
  match them. The probe now resolves the task directory before constructing those paths; the same run returns
  "waiting for rows of tasks 1792 and 1841; task 1877 clip and task 1876 blocks" and exit 1. Existing watch rows
  of task 1841 are still at `rows.txt:2`, which is already handled.
- The guard still refuses the prepared outbound replies note5.txt, note6.txt and note7.txt; the allowed sender
  must post them to ltx-rt-mac. No device job, render, code change, push or notification.
- Remaining: task 1876's all-50-block table and task 1841 arm A's full voice render/likeness. The corrected probe
  remains the wait; the backstop is 06:20 PST.

## Run 7367, 04:46-05:02 PST 12-14: update 6

- Read every arrived record named by the probe. Added the complete task-1792 first + last 4-step and 6-step forward,
  decoded-clip and same-encode flicker rows to item j, plus its arrived Console comparison, closing the not-found
  Console entry. Checked the raw rows rather than relying on the delegate summaries: the 6-step sparse forwards 3-6
  video velocity PCC ends 0.9683. The two forwards files record `rows.jsonl ok=True`, DONE and zero sigma-grid gap.
- Added task 1883's fair-block flicker result to item a: ours / authors' fp32 at lossless encode 1.05x on common
  still blocks and 1.09x on each clip's own stillest blocks, against authors' bf16 1.01x / 1.02x. The withdrawn
  3.814x / 1.248x entries remain explicitly withdrawn. Source `tt-project/t1883/rows/flicker-fair.txt`; an assumed
  `tt-project/t1883/ROWS.txt` does not exist.
- Added task 1876's scoped verdict to item c: LightX2V hedgehog ex4 seed 44, 107 frames, 1344x768, forward 1,
  jobs 152/161 rc 0 on yyz2-d30u08 at bd5ff4ccf50e. All 22 available blocks 0-21 have video-row ratio >=2.0
  (4.40-10.00), so RULE.txt says same as Flash, final. Fed block 0 5.896381% against authors' bf16 0.579358%
  (10.18x); full video/audio velocity errors 40.022570% / 11.386180% against bf16 14.01% / 4.03%. This identifies
  the location of the excess, not the same magnitude as Flash (3.3x) and not its cause. All-50-block table is pending.
- Added task 1841 arm A progress only: `watch/rows.txt:2`, forward00 saved 04:20:51 PST, 61,584,273 bytes. Its
  six-forward render, decode and likeness remain pending. Arm B's measured forward-1 comparison is already in item b.
- `git fetch origin ltx-rt` still gives cfce12888e58. `ttp task FastH3 show 1846`: still queued; no landing added.
- Updated the main file with targeted edits, preserving the other tasks' history. Sync and `cmp` its t1858 copy;
  commit only t1858/FLASH-HANDOVER.md and t1871 paths. No device job, render, code change, push or notification.
- Next wait: LightX2V all-50-block table about 06:10 PST (task 1876's estimate), then arm A's long render.
  notbefore/backstop set for the next batch. Prepared `note7.txt` for the allowed sender; `note5.txt` and `note6.txt`
  from the earlier runs are still unposted because this worker's outbound-note call is guard-refused.
- Corrected an older entry and prepared reply's host: jobs 147/152 were on yyz2-d30u08, not d26u08; the authors'
  fp32/bf16 CPU runs are on d26u08. The old pending entry now labels the correction rather than silently rewriting
  history. The pending probe no longer treats every task-1883 script/note as an unhandled result and watches the
  actual all-50-block table and clip-row paths.

## Run 7341, 03:39-03:50 PST 12-14: update 5

- Spec update of 03:40 PST applied: no 3.81 / 1.25 still-area flicker ratio from task 1877's clip compare is
  accepted as a comparison. The new update-5 paragraph and item-a row explicitly mark those ratios withdrawn.
  This is a factual records update, not optimization, tuning or profiling.
  PSNR and PCC are recorded: authors' bf16 18.86 dB (minimum 18.70) / 0.8862 (minimum 0.8816); our dense device
  16.24 dB (minimum 15.95) / 0.7869 (minimum 0.7727). Task 1883's fair-block rows are still pending.
- Added the two completed LightX2V forward-1 device dumps of task 1876 (jobs 147/152 on yyz2-d26u08, both rc 0,
  62/62 points, 50 blocks each) and named the pending authors'-input comparison. No conclusion yet on same-as-Flash.
- Added task 1841's arm A progress (block 40/50 of forward 1 at 03:12 PST). Task 1877's compare file is
  `/home/smarton/fasth3/data/flash-drift/t1843/rows/clip-bf16-vs-fp32.txt`.
- The 4-step/6-step forwards and flicker result files of task 1792 remain absent at 03:41 PST; its watcher acquired
  the CPU lock at 03:36 PST. Task 1846 remains queued. Remote ltx-rt tip cfce12888e58 (fetched 03:40 PST), from task
  1862; not task 1846. No branch or ref moved.
- Update-5 text for the allowed sender is `note6.txt`; the guard refuses outbound posting. The update-4 `note5.txt`
  is also still unposted; the sender should carry both (update 5 supersedes its pending list).
- No device job, render, code change, push or notification. Unrelated task-1870 tracked edits left untouched.

## Run 7328, 03:22-03:28 PST 12-14: update 4

- Probe passed for `SOL-RECIPE-COMPARE.md` and `watch/rows.txt:1`. The 4-step clip and three flicker files,
  task 1877's clip compare and task 1876's block tables remain pending at 03:26 PST.
- Added update 4 with the measured task 1878 recipe compare: no named sparse arm ran dense_layers 2; Parshwa's
  47-of-47 sparse blocks, T1736_SOL_ALL=1 for tasks 1736/1762 and H3_SOL_DENSE_LAYERS=0 for task 1801 are named.
  NVIDIA's schedule (tau 1.25, dense steps 0-1, blocks 0/1/48/49, prefix sink for text/first+last) and task 1581's
  exact first+last driver-patch run are recorded from the compare file. No new experiment.
- Added arm B's measured forward-1 voice compare from task 1841's run-7320 hand-off and notes: velocity PCC
  0.998434 video / 0.993681 audio, picture reference 0.999831 and voice reference 0.997620; the last 15 of 255
  encoded voice rows differ by 28% against 2.9% in rows 0-239. Full arm A is still running; estimate 19:15-20:30.
- The ltx-rt remote tip was read with ls-remote at 03:24 PST and remains bd5ff4ccf50e; task 1846 is still queued.
  No refs changed, no fetch was made. No outbound note: the guard refuses it. Update-4 text for the allowed sender
  is `tt-project/t1871/note5.txt`, ending [Authored by AI].
- Watch state: handled.txt records the recipe file and rows.txt:1; notbefore 04:15 PST (epoch 1797250500),
  backstop 04:45 PST (epoch 1797252300). Next wake: read new files named by the probe and update only those rows.
- No device job, render, code change, push or notification. Unrelated task-1870 tracked edits left untouched.
- Probe now also watches t1883 fair-flicker rows, t1876 tables and the two LightX2V DONE files. handled.txt
  includes all three arrived files plus t1883/RULE.txt (no results); notbefore 04:45 PST, backstop 05:15 PST.


Files: main `/home/smarton/fasth3/private/flash-handover/FLASH-HANDOVER.md`, tracked copy
`tt-project/t1858/FLASH-HANDOVER.md` (kept byte-equal). No device job, code change or push.

## Run 7322, 02:55-03:02 PST 12-14: update 3

- Woken for the spec's 02:55 PST update, which names task 1843 finished through the final latent. Task 1843 is `done`;
  task 1877 waits on its control's clip compare. No reply to ltx-rt-mac was sent by this worker: its guard refuses outbound
  posting; the update is in the hand-off summary for the allowed sender.
- Added to the hand-over file: four **measured 03:00** rows under item a (block-0 op-by-op, bit-equal weights, final heads
  and six-forward bf16 final latents), with their seed, box/tree, paths and sha256. Head correction explicitly recorded:
  the device heads add nothing (6.75 vs 6.83 %); HiFi4 gains before norm_out, not at the head. The step-by-step fed-input
  read shows the attention product with softmax at 2.161 / 0.171 % ours / authors' bf16 on video, 2.425 / 0.168 text and
  4.592 / 0.174 audio; every other op is about 2x bf16. Step values at forward 2 are equal.
- The half-block HiFi4 table never arrived. Recorded that the final step read supersedes that pending route, not that the
  table ran. The six-forward bf16 control gives final-latent PCC 0.937720 against ours 0.8801. Task 1877's only clip-compare
  remainder is named.
- Item c adds R1 (job 132, yyz2-d30u08): 4/6-step text 9.79 / 13.95 s, first + last 10.27 / 14.70 s medians, seeds 42-44,
  and host loads. It is labelled not clean under the host-load-under-8 rule because of other projects' load.
- Named as arriving: task 1876's `/home/smarton/fasth3/data/lightx2v-block-read/` (only RULE.txt at 02:58 PST),
  `SOL-RECIPE-COMPARE.md` (absent at 02:58 PST, estimate 03:40), and task 1877's clip compare. Task 1841 still has an empty
  watch/rows.txt at 02:58 PST; its two forward-1 renders continue. ltx-rt still bd5ff4ccf50e at the 02:58 PST fetch;
  task 1846 queued.
- Copy synced byte-equal; tp-commit for this task's paths and t1858's file only. Probe additionally watches
  t1877's clip rows, t1876's LightX2V tables and the recipe file. Next notbefore 03:20 PST, backstop 03:50 PST.
- No device job, render, code change, push or notification.

## Run 7294, 01:31-01:45 PST 12-14

- The prepared reply `tt-project/t1866/note2.txt` went to ltx-rt-mac at 01:32 PST as note 6207c8d24c78cd0c
  (`ttp note --reply a63c65cbf6b9ebc4 "$(cat ...)"`; `--reply` takes no `--to`). No earlier send was on record.
- Added to the file (lines stamped 01:37): "Results addendum 2" header line; item j: 6-step first + last rows of
  forwards 1 and 2 (ROWS/fl-early-forwards.txt of 01:30 PST), two more 4-step figures, task 1792's new times
  (4-step clip and flicker rows about 03:20, 03:40 PST at the latest) and a not-found line; item b: arm B block 32
  of 50 at 01:24 PST, arm A block 12 of 50 at 01:27 PST; the missing list and "Still to come" lines to match.
- Short reply with the new rows and times sent at 01:37 PST as note 1ed98f462e020dab (text: `tt-project/t1871/note3.txt`).
  Commit of the file sync and these notes: 28ccae406995.
- Not arrived at 01:35 PST: ROWS/fl4-forwards.txt, ROWS/bf16-flicker/fl4-*.txt, cmp/halves-f1-hifi4mid-vs-abf16.txt
  (job 096), cmp/OK-refend (six-forward bf16 control), any line in watch/rows.txt. ltx-rt tip bd5ff4ccf50e at the
  01:32 PST fetch; task 1846 queued.

## Wake probe

`tt-project/t1871/probe.sh` (read-only): exit 0 when a watched file exists that `handled.txt` does not list and
the clock is past `notbefore`, or when the clock is past `backstop`. Watched: ROWS/fl4-forwards.txt,
ROWS/bf16-flicker/fl4-*.txt, ROWS/fl-forwards.txt, ROWS/bf16-flicker/fl-*.txt, cmp/halves-f1-hifi4mid-vs-abf16.txt,
cmp/OK-refend, and more lines in watch/rows.txt than the last `rows.txt:<n>` line of handled.txt.
Set at this hand-off: notbefore 02:42 PST, backstop 03:45 PST.

## Next step at each wake

1. `bash tt-project/t1871/probe.sh` names what arrived. Read each arrived file (and for task 1843 the end of
   `tt-project/t1843/NOTES.md`, for task 1841 `tt-project/t1841/NOTES.md` and watch/last.txt, for task 1792 the end
   of `tt-project/t1792/NOTES.md`; ROWS/fl-early-forwards.txt for 6-step forwards 3-6).
2. `git fetch origin ltx-rt`; if the tip moved from bd5ff4ccf50e and holds task 1846's commit, add it to item g.
3. Read the main file, add lines **measured HH:MM** (clock from `TZ=America/Los_Angeles date`) with path, seed,
   commit and box in the item (a: task 1843; b: task 1841; j: task 1792), and move the matching lines of the
   missing list and "Still to come". Edit with targeted replacements: other tasks edit the same file.
4. `cp` main over the tracked copy, `cmp`, `tp-commit "tt-project: t1871 ..." tt-project/t1858/FLASH-HANDOVER.md
   tt-project/t1871/...`.
5. Append each handled path to `handled.txt` (one full path a line; `rows.txt:<n>` for the compare rows), set
   `notbefore` and `backstop` for the next batch, hand off `waiting` on the probe again.
   Batches expected (PST 12-14): job 096 and OK-refend by about 02:40; arm B compare 03:00-03:30 and 4-step clip
   and flicker rows 03:20-03:40; arm A forward-1 compare about 03:45; 6-step rows about 04:00-04:30.
6. All in: hand off `done`. Tasks 1792, 1843 and 1841 send their own row notes to ltx-rt-mac; a reply of ours on
   thread a63c65cbf6b9ebc4 is needed only for what those notes leave out. The new update 3 adds LightX2V (1876),
   the recipe compare and the control clip (1877) to the watched results. The prepared update-3 reply is `note4.txt`;
   the worker guard refused sending it, so the allowed sender must send it.
