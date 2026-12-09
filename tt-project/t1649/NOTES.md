# t1649: the proven stop path in the Beanfield lane bodies and drivers (t1588, t1593, t1594)

State at 10:40 EST 12-09 (run 6311): all three lanes restaged; the task is finished. No device job of this task; nothing reaches ltx-rt (`no_push`).

## Per lane
| lane (task folder) | ported | dry cases | restaged | on the box now (sha256, 12) | ledger |
| --- | --- | --- | --- | --- | --- |
| yyz2-c21u08 (t1593) | 610bb9728a6a | 7 of 7 pass | 09:08 EST 12-09 | bin/job1593.sh 9ebb27ee1693, in/drive_flash.py 9ca44728568c | #8697 |
| yyz2-d26u08 (t1594) | 610bb9728a6a | 7 of 7 pass | 09:10 EST 12-09, files only, nothing on its device | bin/job1594.sh 494d96ce0cb5, in/drive_flash.py bd897b96d0a6 | #8696 |
| yyz2-d30u08 (t1588) | 610bb9728a6a | 7 of 7 pass | 10:29 EST 12-09 (detached job `restage-yyz2-d30u08` of run 6277, rc 0, after 84 min on the lane lock) | bin/job1588.sh ace15c74cf10, in/drive_flash.py 9e5befdb7b27 | #8710 |

The earlier files are beside the new ones on each box as `bin/job<n>.sh.pre-t1649` and `in/drive_flash.py.pre-t1649`;
`ttp lock <lane> -- bash tt-project/t1649/restage1649.sh <lane> undo` puts them back; `restage1649.sh <lane> check` reads only.

## What was ported (commit 610bb9728a6a)
- job1588.sh, job1593.sh, job1594.sh: job1598.sh's stop loop. The driver is started directly (no `timeout` wrapper) with
  `T1205_STOP_FILE=$J/stop`; on a stop reason (budget, SIGTERM/HUP/INT to the body, `stop <tag>` mode) the body writes the
  stop file first, sends SIGTERM at 4 s only if the driver catches it, SIGUSR1 (stack dump) at 8 s, never SIGKILL, and
  waits for the driver's own exit. Exit codes (0, 7, 75, 3, 4 or 9, 6, 2) and the 150..570 s budget are unchanged.
- drive_flash1588.py, drive_flash1593.py, drive_flash1594.py: the diff of drive_flash1598.py (8382d9212763): handlers set
  at import, a stop-file watcher, a gate before the device open, nothing raises during the close. With no
  `T1205_STOP_FILE` the driver looks at `<root>/stop-request`, so an older body still runs it.

## Dry cases (dry1649.sh, commit 909f0dbb015f; blx04 CPUs, nice 19, stand-in driver, no device; 08:57-09:10 EST)
`harness/bin/fasth3-cpu bash t1649/dry1649.sh <1588|1593|1594>`; log /home/smarton/fasth3/data/t1649/dry-all.log.
Each cell: body's exit code, seconds of the case; the driver's end after the stop. Every case ended with the driver's
own exit; no SIGKILL exists in the bodies (static check).
| case | 1588 | 1593 | 1594 |
| --- | --- | --- | --- |
| A `stop <tag>` mode, driver takes the stop file | 7, 10 s; 0.2 s | 7, 13 s; 0.2 s | 7, 9 s; 0.2 s |
| B SIGTERM to the body, driver without stop file: SIGTERM at 4 s | 7, 13 s; 4.3 s | 7, 13 s; 4.2 s | 7, 15 s; 4.4 s |
| C normal end | 0, 8 s | 0, 9 s | 0, 9 s |
| D driver deaf to SIGTERM: no SIGTERM, SIGUSR1 at 8 s, the body waits | 0, 18 s; 9.0 s | 0, 17 s; 8.8 s | 0, 18 s; 9.0 s |
| E the caller's pipe is gone, then SIGTERM | 7, 9 s | 7, 10 s | 7, 9 s |
| G stop before the device open (the gate skips the test) | 7, 8 s; 1.5 s | 7, 7 s; 1.5 s | 7, 8 s; 1.5 s |
| F the 150 s budget: stop file at 145 s | 7, 145 s; 0.2 s | 7, 145 s; 0.2 s | 7, 145 s; 0.2 s |

## The normal-path check (no job of this task)
The first regular job of another task that runs through the lane's `bin/job<n>.sh` after the restage time:
`<lane folder>/jobs/<tag>/flash.log` on the box. It must show `T1205 gate: no stop, the device opens next`,
`T1205 body ends: the fixture closes the device`, `1 passed` and the body's `DONE` line with exit 0.
Lane folders: /mnt/raid/smarton/fasth3-c21u08, /home/smarton/fasth3-d26u08 (device out, Quad's repair: no job until it
is back), /mnt/raid/smarton/fasth3-d30u08. The chains on the lanes this morning (tasks 1633, 1634, 1643, 1647) run
their own bodies and drivers, not the restaged files; by grep, t1612/job1612.sh and t1637/job1637.sh still have the old trap.

## What a new task copies
The lane's own pair: `tt-project/t1593/job1593.sh` + `tt-project/t1593/drive_flash1593.py` (yyz2-c21u08),
`t1588/job1588.sh` + `t1588/drive_flash1588.py` (yyz2-d30u08), `t1594/job1594.sh` + `t1594/drive_flash1594.py`
(yyz2-d26u08); t1593's pair is the template for a new lane. Check a changed body with `t1649/dry1649.sh`.

## Read back at 10:35 EST 12-09 (run 6311)
- `restage1649.sh <lane> check` on all three lanes: both files `(new)`, job.lock free, 2 `.pre-t1649` copies each.
- Ledger: #8710 (yyz2-d30u08), #8697 (yyz2-c21u08), #8696 (yyz2-d26u08); the last two show under `ttp machines change list <alias> --all`
  (their end has passed). The hand-off text of run 6277's wake ("c21u08 ledger failed, d26u08 not restaged") was wrong: the box check
  and the ledger disprove it.
- Normal-path check still open on every lane: the jobs that ran after the restage (yyz2-c21u08: tasks 1634 and 1644 and `d66-*`;
  yyz2-d30u08: `dev1-152911`, `p48-153040-1`) ran their tasks' own bodies; none of their flash.log has the `T1205 gate` line.
- Bodies in task folders that still have `trap 'true' TERM HUP INT` (by grep): t1526/arm1526d.sh, t1591/job1591.sh, t1597/job1597.sh,
  t1612/job1612.sh, t1637/job1637.sh. A task that copies one of them gets the old stop behaviour: copy the lane's own pair instead.
