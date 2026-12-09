# t1658 notes (state at 13:00 EST 12-09, run 6348: every cell is settled, the hand-off is `done`)

Goal: FastH3 jobs on the lanes yyz2-c21u08, yyz2-d30u08, yyz2-d26u08 and on f201 run a body and driver with the stop
path of commit 610bb9728a6a (task 1649); the normal path read once per lane from a real job's log. No device job here.

## Done
- Ported with port1658.py + driver.diff, dry-checked with t1649/dry1649.sh (7 of 7 cases each: 1597, 1591, 1612,
  1637; the lane's own job1593.sh as the control; log state/runs/6333/dry1658.log) and committed:
  t1597 pair 0dd3a8c08700, t1591 pair c42b226232c0, t1612 pair c7bdbe45b209, t1637 pair a2ab85d9299f,
  t1526/arm1526d.sh + drive_flash1526.py 167f5918ff46 (static check and bash -n only: dry1649.sh has no case set for it).
- f201 restaged 12:39 EST 12-09 under the f201 lock, nothing running or queued (restage1658.sh f201): bin/job1597.sh
  8dc18b65ed22, in/drive_flash.py 779a79717bd5; the earlier files stay beside them as .pre-t1658; ledger entry 8745.
  Undo: `ttp lock f201 -- bash tt-project/t1658/restage1658.sh f201 undo`. No job has run on f201 since.
- Lanes' own pairs are whole after run 6317's unfinished end (sha256 equal to the tracked copies, job.lock free):
  d30u08 job1588.sh ace15c74cf10 + drive_flash.py 9e5befdb7b27; c21u08 job1593.sh 9ebb27ee1693 + 9ca44728568c;
  d26u08 job1594.sh 494d96ce0cb5 + bd897b96d0a6. Nothing was restaged.
- Recipe: PORT-STOPPATH.md (port1658.py takes a job number as 4th argument for bodies copied from a family).
- Scratch of earlier runs moved from /tmp/t1658 to /home/smarton/fasth3/data/t1658/from-tmp.

## Open chains at 12:55 EST (OLDBODY notes posted)
- task 1652 (running): t1652/job1652.sh (staged on d30u08 as bin/job1652.sh): old trap + timeout -k; its driver has
  T1205_STOP_FILE already; port1658.py misses 5 anchors there, the loop goes in by hand.
- task 1660 (running): lane/job1660.sh + drive_flash1660.py (staged on c21u08): old trap, no stop file;
  `port1658.py 1612 lane/job1660.sh <out> 1660` finds every anchor, driver.diff applies.
- task 1661 (running): t1661/job1661.sh + drive_flash1661.py (staged on d30u08 in t1661/): old trap, no stop file;
  the port tool finds every anchor; driver.diff hunk 2 goes in by hand.
- task 1656 (running): ported (job1656.sh 303fc49420b0 + drive_flash1656.py 58aba4ade93b on both lanes).
- task 1663: the same loop under its own names (T1663_STOP_FILE, `T1663 gate`).
- finished, old body, earlier notes: 1633 (job1633.sh), 1653 (job1653.sh), 1654 (lane/job1654.sh).
- Not ported, in finished tasks' folders: t1603/lane/job1603.sh, t1622/lane/job1622.sh, t1644/lane/job1644.sh (the
  tool finds every anchor; drivers not in those folders), t1653/job1653.sh, t1467/job1467.sh, t1467/flashtask1467.sh.
- Old staged copies still on the lanes (nobody's open chain names them): c21u08 bin/job1603.sh, job1612.sh,
  job1617.sh, job1634.sh, job1637.sh; d30u08 bin/job1612.sh, job1631.sh, job1637.sh, job1648.sh, job1653.sh.

## Normal path (read 12:55 EST; `bash tt-project/t1658/wait1658.sh pick [<alias> <folder>]` repeats it)
- yyz2-c21u08: confirmed. Task 1656's job k1656t1-172823 (t1656/jobs/k1656t1-172823-base/flash.log): gate line
  12:28:44 EST, body-ends line 12:30:46 EST, `1 passed, 2 warnings in 123.36s`; caller's log
  /home/smarton/fasth3/data/t1656/chain/yyz2-c21u08/k1656t1-172823.log: `job1656 12:30:53 EST: DONE flash: ...`, rc=0.
- yyz2-d30u08: confirmed. Task 1656's job k1656c11-172001, arms base and fac: gate 12:20:47 and 12:22:48 EST,
  body ends 12:22:31 and 12:26:38 EST, `1 passed` twice (104.91 s, 230.22 s), DONE lines 12:22:36 and 12:26:43 EST,
  rc=0. Also task 1663's job 1663-j2 (12:35-12:36 EST, same loop under T1663 names): 1 passed, DONE, rc=0.
- Both are task 1656's port of the loop (its five stop lines equal job1593.sh's), not the lanes' own pair: no job has
  run bin/job1588.sh or bin/job1593.sh since their restage by task 1649. No miss, so no undo.
- yyz2-d26u08: not runnable (device out until Quad's tray repair).

## Left (follow-ups in run 6348's result.json)
- tasks 1652, 1660, 1661 port between their jobs (the coordinator steers them);
- the first job on f201 and the first job of a lane's own pair give the same four lines: read with wait1658.sh;
- old staged copies on the lanes and the finished tasks' source bodies above.
