# Task 1840: Flash 4-step dense, max pass skipped: picture rows against the twin

State at 21:25 PST 12-13 (run 7190). Nothing is pushed (no_push: measure and notes only).

## Done
- rule: `RULE.txt` (written before any clip): same picture = every frame pair PSNR >= 40 dB and no difference in the look.
- Task 1811 kept no exported clips of both arms, so device jobs are needed.
- Box yyz2-c21u08, folder `/mnt/raid/smarton/fasth3-c21u08/t1840` (ledger entry 10194, expires 12-14 12:00 PST):
  staged and set up by `setup1840.sh` (SETUP1840 OK).
- Job p0 (cold twin from the private kernel root, define 2): 21:10-21:18 PST under the box lock, rc 0, 481 s on the
  device, host load 25.88 -> 30.99. Seed-42 clips of both kinds exist under `out/t1840p0-served/`.

## What changed for the coordinator's updates
- 21:10 PST (message 5636, order o913): took the lock and ran p0 at once, no wait.
- 21:15 PST: the chain got a broker check.
- 21:20 PST: job b0 had queued on the box lock behind tt-buddy's broker install at 21:18 PST; withdrawn at 21:19 PST
  before it started (log kept as `chain/b0.log.withdrawn-2119`). The remaining jobs go through the box's broker:
  `run1840.sh <name>` on the box, sent by `chain1840.sh` with `tt-device-mcp run-bg -t 600 --preemptable`.
  The broker answered on the box at 21:22 PST.

## Running / next
- Chain (detached, name chain1840c in the run folder): `bash tt-project/t1840/chain1840.sh b0 ab`.
  State under `/home/smarton/fasth3/data/flash-skipmax/chain/` (`<name>.rc`, `<name>.log`, `jobs.txt`).
  b0 = cold skip-max kernels + seed-42 clips (about 8 min); ab = both arms, seeds 42-44, both kinds (ab-2 / ab-3 if
  stopped on time). A job with an .rc file is not sent again: start the chain again after a stop.
- Reads: `read1840.py` (psnr, reads, looks, pairs; imports task 1815's read1815.py) through `post1840.sh` (to write):
  steps put, check, enc (crf 23), psnr, reads, pairs, looks, bg (bgstab.py), fetch to
  `/home/smarton/fasth3/data/flash-skipmax/`. On the box at nice 19 on CPUs 36-47 (task 1792's render has 8-31).
- Then `rows1840.py` (to write): the ROWS lines, the row for Table 2 of
  `/home/smarton/fasth3/private/best-timings/FLASH-LEFT.md` (before-copy in the results folder), with task 1811's
  seconds beside (9.83 s -> about 9.34 s text; gap to 8.0 s about 1.34 s).
- Last: delete the yuvs on the box, close ledger entry 10194 after the undo, `tp-commit --check`, result.json.

## State 21:33 PST 12-13 (after the 21:27 PST update: both boxes' brokers take jobs)
- 21:27 PST update taken: every further device job goes through the box's broker (`tt-device-mcp run-bg -t 600 --preemptable`),
  none direct. `chain1840.sh` is broker-only; the detached chain `chain1840c` (log and rc in run folder 7190) sends b0, then ab.
- p0 (twin, cold): rc 0, 481 s, 21:10-21:18 PST, under the box lock (before the broker).
- b0 (arm, cold): broker job 004, rc 0, 148 s on the device, 21:29-21:32 PST.
- ab (twin then arm, seeds 42-44, text and first + last): broker job 005, sent 21:32 PST. Stopped on its time: the chain sends
  ab-2, then ab-3 (finished clips are skipped). Its state: `/home/smarton/fasth3/data/flash-skipmax/chain/{ab,ab-2,ab-3}.rc`.
- Read side written: `box1840.sh` (on the box, in phases so our busy threads stay near 14; CPUs 36-47, nice 19),
  `read1840.py`. To write: `post1840.sh` (put, check of the read kit against task 1815's recorded figures, wait for ab rc 0,
  box1840.sh all, fetch rows / looks / pairs) and `rows1840.py` (ROWS lines, verdict by RULE.txt, the Table 2 row).
- Next step: start `ttp detach post1840 --idle-ok "waits on the chain and the box's CPU reads" -- bash tt-project/t1840/post1840.sh`,
  then rows1840.py over `/home/smarton/fasth3/data/flash-skipmax/rows`, look at the look sheets, the ROWS and PATHS notes,
  the dated row in Table 2 of `/home/smarton/fasth3/private/best-timings/FLASH-LEFT.md`, clean the box folder
  (ledger entry 10194), result.json.

## State 21:39 PST 12-13 (7th compaction)
- `post1840.sh` written and started detached at 21:33 PST (`post1840`, log and rc in run folder 7190): put done, reader check
  ok (fine 0.0685 / 0.0959, still-area 0.0307: as task 1815 recorded). It waits for ab rc 0, then runs `box1840.sh all` on the
  box and fetches rows, looks and pairs to `/home/smarton/fasth3/data/flash-skipmax/`.
- `rows1840.py ROWS_DIR LOOKS_DIR OUT_DIR` written (compiles; not yet run on data): rows.txt, notes.txt (the ROWS lines),
  verdict.json. The look verdicts go in `rows/look.json` ({"text s42": "same" | "changed: ..."}) after I view
  `looks/crop-*.jpg` and `looks/full-*.jpg`.
- Coordinator update 21:35 PST: ttproject's bench kernel faulted chip 9 of yyz2-c21u08. No further device job of ours there
  until the box is cleared: `chain/ab-2.rc` and `ab-3.rc` hold 75 on purpose (see `chain/HOLD-c21u08.txt`), so the chain sends
  nothing after ab. ab (broker job 005) was sent before the update and is left to end (twin half ended rc 0 after 187 s,
  arm half started 21:35:10 PST). Broker list on the box: only our 004 (b0) and 005 (ab) since its start at 21:18:51 PST.
- Check that the jobs ended whole: the repeat controls in psnr.json (p0's and b0's seed-42 clips against ab's, same arm).
  If ab or b0 is not whole: run it again on yyz2-d30u08 through its broker (Flash weights `/mnt/raid/smarton/fasth3-t1793/flash`).
- To send: one note to ttproject (`ttp note --reply 478415aa07535c43`): our broker jobs 21:20-21:35 PST with end times and exit
  codes, task 1792's CPU render on CPUs 8-31, we hold device jobs off the box, no reset.
- No seconds row is reported from these jobs (task 1811's seconds only), so the chip-clock check has no row to leave out.
- Next step: when `post1840.rc` is 0: `python3 -I tt-project/t1840/rows1840.py $R/rows $R/looks $R`, view the sheets, write
  `rows/look.json`, run it again, send the ROWS and PATHS notes, add the dated row to Table 2 of
  `/home/smarton/fasth3/private/best-timings/FLASH-LEFT.md` (before-copy in $R), delete the box folder (undo of ledger entry
  10194) and close the entry, result.json. (R=/home/smarton/fasth3/data/flash-skipmax)

## State 21:43 PST 12-13 (after the 8th compaction)
- The 21:35 PST chip-fault line on yyz2-c21u08 is withdrawn (update 21:42 PST): the hold files are gone
  (`chain/HOLD-c21u08.withdrawn-2142.txt` kept as a record). One reply went to ttproject (cd4ec3f53966fbad).
- Device jobs done: p0 (twin cold, under the lock, 21:10-21:18 PST, rc 0), b0 (arm cold, broker job 004,
  21:29-21:32 PST, rc 0), ab (the picture job, broker job 005, 21:32-21:38 PST, rc 0; both arms in it).
- Reads on the box done 21:38-21:40 PST; `post1840` ended rc 0 at 21:41 PST: rows, looks and pairs are in
  `/home/smarton/fasth3/data/flash-skipmax/{rows,looks,pairs}`.
- First rows (arm against twin, lowest frame PSNR / clip PCC): text 12.23 / -0.014, 12.20 / 0.036, 11.47 / -0.035;
  first + last 13.39 / 0.071, 13.22 / 0.059, 13.73 / 0.042 (seeds 42, 43, 44). Bar 40 dB: changed picture, 6 of 6.
  Controls (seed 42, both kinds): twin repeat and arm repeat bit-equal, 243 of 243 frames.
- rows1840.py: a bit-equal pair (psnr None) is read as inf.
- Next: `python3 -I tt-project/t1840/rows1840.py $R/rows $R/looks $R`, read the flicker / background / luma / detail
  lines, look at the sheets, write `rows/look.json`, run it again, send the six ROWS notes and the PATHS note,
  add the dated row to Table 2 of FLASH-LEFT.md, delete the box folder (ledger entry 10194), result.json.

## Result 21:47 PST 12-13: done
- Verdict by RULE.txt: **changed picture** on both kinds, 6 of 6 clips; the first pass is missed and reported.
  More than changed: the arm gives no picture. The define puts 1.0 in place of every row max (the kernel's own
  comment: "the output is not to be used"), and the clips hold no scene: a flat brown (text) or olive (first + last)
  field with a fine tile pattern at frames 8, 24, 120 and 230; the start and last pictures are not held.
- Rows (seeds 42, 43, 44), arm against twin, same noise:
  - text: lowest frame PSNR 12.2, 12.2, 11.5 dB; PCC -0.014, 0.036, -0.035; still-area flicker arm 3.43, 4.47, 5.88
    against twin 0.031, 0.022, 0.034 (Console 0.037, 0.028, none); fine windows arm 2.6-4.8 against twin 0.07-0.36;
    background ratio 10.4, 15.7, 17.3 (bar 1.10).
  - first + last: lowest frame PSNR 13.4, 13.2, 13.7 dB; PCC 0.071, 0.059, 0.042; sign text arm 1.15, 1.41, 1.85
    against twin 0.069, 0.067, 0.063 (Console 0.146, 0.148, 0.183); leaves arm 1.17, 1.47, 1.89 against twin 0.096,
    0.082, 0.088 (Console 0.139, 0.168, 0.148); still area arm 2.52, 3.14, 3.42 against twin 0.029, 0.022, 0.024;
    background ratio not judged, 1.71, 1.13.
  - The twin is at or under Console on every scale that has a Console figure; the arm on none.
  - Luma (raw clips) and detail are in rows.txt; they describe the flat field, not a scene.
- Controls: twin repeat and arm repeat bit-equal (seed 42, both kinds, 243 of 243 frames).
- Table 2 of /home/smarton/fasth3/private/best-timings/FLASH-LEFT.md has the dated row (line 83); the copy from
  before is /home/smarton/fasth3/data/flash-skipmax/FLASH-LEFT.before-t1840.md.
- Box: folder t1840 on yyz2-c21u08 removed, ledger entry 10194 closed. Box seconds: 481 + 148 + 366 = 995 s.
- No seconds row is reported from these jobs (task 1811's seconds only), so the chip clock rule leaves out nothing.
- Nothing is left to do. The arm stays off.
