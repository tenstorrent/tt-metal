# t1649: the proven stop path in the Beanfield lane bodies and drivers (t1588, t1593, t1594)

State at 09:06 EST 12-09 (run 6277). No device job of this task; nothing reaches ltx-rt (`no_push`).

## Done
- Port (commit 610bb9728a6a): job1588.sh, job1593.sh, job1594.sh get job1598.sh's stop loop (stop file `$J/stop` first,
  SIGTERM at 4 s only if the driver catches it, SIGUSR1 at 8 s, no SIGKILL, no `timeout` wrapper, a `stop <tag>` mode);
  drive_flash1588.py, drive_flash1593.py, drive_flash1594.py get the diff of drive_flash1598.py (8382d9212763).
  Exit codes and the 150..570 s budget are unchanged. port1649.py did it from the pre-port files.
- Dry cases (dry1649.sh, commit 909f0dbb015f): `harness/bin/fasth3-cpu bash t1649/dry1649.sh <1588|1593|1594>` on blx04's
  CPUs, stand-in driver, no device. Cases A (stop mode), B (SIGTERM, driver without stop file), C (normal end),
  D (driver deaf to SIGTERM), E (caller's pipe gone), G (stop before the device open), F (150 s budget).
  Results in /home/smarton/fasth3/data/t1649/dry-all.log: 1588 all ok (09:01 EST), 1593 A-E,G ok (F running), 1594 next.
- Restage tooling (commit b9f7b9b4e843, chain changed after): restage1649.sh `<lane> [restage|undo|check]` (temp name then mv
  under the lane's own job.lock, sha256 base check, `.pre-t1649` copies, change-ledger entry, RESULT file in
  /home/smarton/fasth3/data/t1649/stage-<n>/); chain1649.sh `<lane>` = gate on that lane's dry verdict, then restage1649.sh.

## Next
1. Launch per lane: `ttp detach --lock <lane> --step deploy --idle-ok "waits on the <lane> lock" restage-<lane> -- bash
   tt-project/t1649/chain1649.sh <lane>` (only once `DRY: <n> all ok` is in dry-all.log; a lane with a job waits on the lock).
2. Read `/home/smarton/fasth3/data/t1649/stage-<n>/RESULT` (`RESTAGED <lane> ... ledger ok`) and the detach logs in the run folder.
3. result.json: cells port, dry-cases, restage-d30u08, restage-c21u08, restage-d26u08; `waiting` on the detach rc files
   if a lane is still busy.

## Lanes at 08:58 EST
- yyz2-d26u08 (1594): free; pre-port files on the box; its device is out (Quad's repair): files only.
- yyz2-d30u08 (1588): busy, FastH3 task 1647's chain. yyz2-c21u08 (1593): busy, FastH3 task 1633's canvas chain.
