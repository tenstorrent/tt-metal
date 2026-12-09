# Task 1610: scoring host yyz2-c31u02 and a second scoring host (yyz2-c21u08)

All times EST (America/Toronto), 2026-12-09.

## Done
- 01:59: `timeout 20 ssh -o BatchMode=yes yyz2-c31u02 true` answered (rc 0).
- 02:05: smoke score through `fasth3-score --bean --list` on yyz2-c31u02, rc 0, the row is the known row exactly:
  subject_consistency 0.9758637600447521, background_consistency 0.9862827629097237, imaging_quality 0.7850762405709475
  (clip `/home/smarton/fasth3/data/t1445/post/clips/flashA-ex4s-n243-f6-e-s42-raw.mp4`; list and log in
  `/home/smarton/fasth3/data/t1610/smoke.c31u02.*`). 171 s scoring, 234 s with copies.
- Why task 1574's list died: yyz2-c31u02 rebooted at 00:24-00:26 and at 01:46-01:48 (boot list of its journal). The
  last journal lines before each are Quad's tray test (`ipmitool raw` from `/mnt/raid/smarton/traytest-t15372-*`,
  Quad's row `busy #15422 run.sh`). Most likely that test power-cycles the box; not proven. Whether it reboots again
  is not known.
- 02:06: progress note for tasks 1561 and 1574 (scoring works again on yyz2-c31u02, call as before, restart the list).
- The dead driver's stale run folders removed (host `runs/1796798747-2502474`, local `state/fasth3-score/bean/` same key).
- Harness commit 3dc8223f: yyz2-c21u08 is last on the driver's default host list and on `bin/fasth3-boxes-cpu-only.txt`
  (until 12-15), with a test. Without a parity file the driver skips it.
- Ledger entry 8497 on yyz2-c21u08: the scoring stage at `/mnt/raid/smarton/fasth3-score`, undo `rm -rf` of that folder.
- sha256 of blx04's 28 model files: `/home/smarton/fasth3/data/t1610/sha.blx04.txt`.

## Running
- `tt-project/t1610/chain1610.sh` detached at 02:15 as `chain1610` of run 6073 (pid 1131057 on blx04):
  wait for the yyz2-c21u08 lock, stage, sha256 against blx04, parity clip, parity file, route check.
  Log `/home/smarton/fasth3/data/t1610/chain.log`; markers `DONE` / `FAILED` in the same folder.
- The lock was held in read mode by ttproject's spilled checks since 01:29 with FastH3 task 1593 queued for a device
  job, so the chain's first step is a wait in that queue.

## Next step
- The chain waits for the lock up to 25 min a try and gives up 3 h after its start (about 05:15).
- `cat /home/smarton/fasth3/data/t1610/chain.log`. DONE: hand off done with the parity row
  (`tt-project/state/fasth3-score/bean-parity.yyz2-c21u08`). FAILED: read the reason; a rerun of the chain resumes
  (`ttp detach chain1610 --idle-ok "..." -- tt-project/t1610/chain1610.sh`). If it cannot pass, take the yyz2-c21u08
  line out of the default list and the cpu-only list, remove `/mnt/raid/smarton/fasth3-score` there and close 8497.
