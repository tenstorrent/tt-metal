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
