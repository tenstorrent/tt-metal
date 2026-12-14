# Task 1804: LightX2V + reference sheet, no anchored picture (one short device job on yyz2-d30u08)

Times PST, 2026-12-13. Measure only (`no_push`).

## Done
- 16:48 records read: no clip or row of LightX2V with the sheet as the only reference (tasks 1789 and 1802 always
  anchored a picture). FIRST note posted ("no record, job follows").
- 16:50 rule committed before any clip: `RULE-noanchor.txt` (commit b7a698d80a91). Never rewrite it.
- 16:50 pre-checks: staged tree b5fe2096ada7 on the box, task 1789's clips there (out/lx-st/ref = sheet + start, 4 fwd;
  out/lx-st/fl = plain twin), 32 chips, no HOLD, job.lock free.
- Scripts (from task 1802's): `drive1804.py` (arm `noanc`: refs = [sheet]; the noise hook draws one anchor block from
  the request's generator and drops it, so video and audio noise equal task 1789's; sheet block from seed + 3000003),
  `job1804.sh` (box side; refuses to start if it cannot end by 19:15 PST, epoch 1797218100), `send1804.sh` (sender:
  budget 360 s, stays out while anyone waits at the box lock, HELD note if too late), `read1804.py` + `read1804.sh`
  (CPU read on the box: tw / st4 / noanc), `run1804.sh` (chain, then reader; one detached run).

## Device job (done)
- Detached run `run1804` (run 7107: state/runs/7107/run1804.log / .rc), launched 16:57 PST. Change ledger entry 10099
  (folder t1804 on the box, expires 12-16 16:00).
- Job t1804-1: 16:58:39 to 17:00:40 PST, 102 s, rc 0, box load1 7.77; box-hours row added by the sender. Log
  /home/smarton/fasth3/data/ref-cells-base/jobs/t1804-1.log; rows out/noanchor-lx/noanc/results.jsonl.
- Noise: hooked true on every clip; video, audio and sheet sha per seed equal task 1789's st4 rows, and the dropped
  anchor block equals st4's anchor block (checked against out/fwd-lx/read/noise.json). 1008 condition rows (st4 2016).
- First read from the job's own per-frame mean Y (whole frame, as levels; the reader's rows leave a 16-pixel border
  out): the clips are FLAT at a low level from frame 0 on, they do not fall:
  s42 mid(60-180) 81.7 (-46.8 vs 128.5), f0 85.7; s43 89.7 (-38.8), f0 89.4; s44 89.1 (-39.4), f0 92.9.
  Whether that is dark by the look is not yet judged (rule: both the number and the look).
- 17:01 the reader (second half of run1804) waits at the CPU lock behind task 1793's device job.

## Reads and table (done, 17:31 PST 12-13)
- Reader rc 0; rows /home/smarton/fasth3/data/ref-cells-base/out/noanchor-lx/read/rows.md.
- Result under RULE-noanchor.txt: dark by itself 0 of 3 (number 3 of 3 past the line: middle -46.2 / -38.8 / -39.3 vs
  128.5; look 0 of 3: normally lit scenes of the model's own, flat from frame 0). Reference held 3 of 3.
- The look was read by the task from the frames (grids of all three seeds; full size s42 f8, f60, f120; s43 f24, f120;
  s44 f120, f235), not by a person.
- Added read, written 17:23 PST after the first look, no part of the rule, no line: read1804b.py / read1804b.sh
  (luma percentiles; read/spread.md). It does not settle dimmed against darker scene.
- Side finding: seed 42 shows the sheet as a picture in the scene at frames 0-60.
- Pages and rule copied to /home/smarton/fasth3/private/fl2v-ref/cells-base/noanchor-lx-* and
  /home/smarton/fasth3/private/fl2v-ref/RULE-noanchor.txt.
- Section 'Added 2026-12-13 17:31 PST (task #1804)' appended to /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md;
  its fix line (line 14) has the update sentence. Copy of the file from before: run folder 7115,
  CELLS-base.before-t1804.md.
- Notes ROWS and PATHS posted 17:32 PST.

## Next step
None for this task: hand-off written to the run folder's result.json (status done, no_push). Proposed follow-up, not
started: the sheet + start cell with the start picture at two levels (128.5 and dimmed to about 88), seeds 42-44, same
noise, one short device job.
