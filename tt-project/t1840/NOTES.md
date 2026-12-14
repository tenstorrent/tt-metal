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
