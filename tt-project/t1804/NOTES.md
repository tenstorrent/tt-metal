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

## Running
- See "Launch" below for the detached run's name and rc file.

## Next step
1. When the detached run ended: `tail -n 40 <run folder>/run1804.log`; job log
   /home/smarton/fasth3/data/ref-cells-base/jobs/t1804-1.log (ROW lines: `hooked` true; noise shas in
   out/noanchor-lx/read/noise.json: video, audio, sheet equal to st4's).
2. Rows: /home/smarton/fasth3/data/ref-cells-base/out/noanchor-lx/read/rows.md; grids noanchor-s<seed>.jpg; full-size
   look frames read/look/noanc-s<seed>-f<frame>.jpg. Apply RULE-noanchor.txt (dark by itself k of 3; reference held).
3. Pages to /home/smarton/fasth3/private/fl2v-ref/cells-base/noanchor-lx-s<seed>.jpg/.mp4; dated section at the end of
   /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md (head line under its heading); fix line (line 14) updated.
4. Notes `ROWS lightx2v refs no-anchor: ...` and `PATHS lightx2v refs no-anchor: ...`; result.json with `message`,
   `cells` (records, rule, device-job, reads, table), `no_push`.
- If the run ended with 9: the HELD note is posted; hand off with cells device-job, reads, table unrunnable.
