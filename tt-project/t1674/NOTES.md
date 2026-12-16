# Task 1674: undo FastH3's old files on f201 (finished 15:46 PST 12-16)

## Done in run 8106
- Step 0: f201's outage record is OPEN (`ttp machines outage`, filed under om-f2-gbh01: Mac bridge route down since
  13:37 PST 12-16, record until 16:00 PST). `ttp occupancy f201 --step test` and `ttp lock --probe f201` exit 75.
  No ssh to f201 was made. Nothing was removed on f201.
- Renewed by 7 days (end 2026-12-23 14:02 PST): entries 8762, 8763 (task 1668), 8823, 8832 (task 1684), 9730 (task 1716).
- Entry 8745 (follow-up 17963) is already closed: auto-closed 2026-12-09 10:40 PST (no-op undo, expired).
- `/home/smarton/fasth3/data/t1668/undo1668f.sh` mended (follow-up 17927): it removes only out/fl1668-*, jobs/t1668-*,
  in/drive_flash1668.py, tasks/t1668-*.env; tree-29a433ebbce3 and in/frames/ex4-{first,last}-z768x1344.png stay.
  Old copy: undo1668f.sh.pre-t1674. `ttp killscan` clean.
- Project host: `/home/smarton/fasth3/data/t1059` removed (1.8 GiB; 0 symlinks, one device, all smarton's, no process
  used it); entry 6765 closed. Its rows stay in tt-project/t1059/.
- Task 1716: its rows and clips are on the project host (/home/smarton/fasth3/data/t1716: ROWS-1716.tsv,
  DEVICE-ROWS-1716.tsv, out/, f201/); nothing needs copying from f201.

## Plan as it stood before run 8156 (all done below)
1. Read-only on f201: no HOLD file, no FastH3 job running or waiting; does another task's job script or tasks file name
   tree-29a433ebbce3 or the two ex4 pictures (say so in the hand-off); is tree-047085ee885d read by another task; is
   bin/job1597.sh the box's current job body (it stays).
2. `ttp lock f201 -- bash /home/smarton/fasth3/data/t1668/undo1668f.sh`; check no fl1668 / t1668 name left in out/,
   jobs/, tasks/; `ttp machines change close 8762` and `8763`.
3. Under `ttp lock f201`: the undo commands of 8823 and 8832 (`ttp machines change list f201`), check the paths are
   gone, close both. If tree-047085ee885d is read by another task: leave it, say so, renew 8823.
4. t1716: owner's agent's rule (message id 5106): only our own files, nothing inside a symlink or mount point to
   another place (`find -xdev`, no following of links), no process of anyone uses it; then
   `ssh f201 rm -rf /home/smarton/fasth3-f201/t1716`, close 9730, say what was freed. Task 1707's tree is not touched.
5. Follow-up 17963: only if a real FastH3 job has run f201's restaged job body since 12:39 EST 12-09:
   `bash tt-project/t1658/wait1658.sh pick f201 /home/smarton/fasth3-f201`; report the gate line, the body-ends line,
   passed and DONE. No device job, no reset, no sudo.
Still not possible then: renew the five entries by 7 days again and hand off `waiting`.

## Done in run 8156 (15:37-15:46 PST 12-16)
- Gates at 15:38 and again before each write: no outage record for f201, `ttp occupancy f201 --step test` free (no live
  stream), `ttp lock --probe f201` free, no HOLD file in the lane folder. Broker on f201: only job 962 of ltx-host (the
  serving worker) running, nothing queued, no FastH3 job running or waiting.
- Read-only checks: every path to remove was smarton's, no symlink out of it, no mount point inside, no process
  using it. tree-29a433ebbce3 is named only by tasks/t1668-{s,x}.env, tree-047085ee885d only by tasks/t1684.env; no other
  job script on f201 and no current task folder in the root names either. The literal name of the fitted pictures
  (ex4-*-z768x1344.png) is in no job script on f201; in/drive_flash.py, in/cases.json, bin/job1597.sh and bin/job1667f.sh
  name `ex4` pictures. The two fitted pictures and tree-29a433ebbce3 were left in place (lane entry 8483 covers them).
- Follow-up 17963, read before the removal: `wait1658.sh cands f201 /home/smarton/fasth3-f201` lists t1667-tm-a1 (gate=1
  body=1 passed=1), t1667-tm-a2 and -a3 (gate=1 body=0 passed=0), t1668-fs-1 and t1668-fx-1 (gate=1 body=1 passed=1),
  t1684-j1 (gate=2 body=2 passed=3); all ran after the 12:39 EST 12-09 restage. `pick` printed
  `OK t1668-fs-1 jobs/t1668-fs-1/flash.log gate=1 body=1 passed=1 age_min=10245 | RESULT DONE`.
- `ttp lock f201 -- bash /home/smarton/fasth3/data/t1668/undo1668f.sh`: `left: 0`, rc 0. Removed: out/fl1668-s,
  out/fl1668-x (2140 MiB each), jobs/t1668-fs-1, jobs/t1668-fx-1, in/drive_flash1668.py, tasks/t1668-s.env,
  tasks/t1668-x.env. Their clips are on the project host (/home/smarton/fasth3/data/t1668/out-f201).
- The recorded undo commands of entries 8823 and 8832 under `ttp lock f201`: tree-047085ee885d (222 MiB),
  in/drive_flash1684.py, tasks/t1684.env, out/fl1684a, out/fl1684a-on, out/fl1684a-off (1709 MiB each) are gone;
  free space went from 3069855 M to 3073538 M. jobs/t1684-j1 (logs, under 1 MiB) is in neither entry and stays.
- Entry 9730: /home/smarton/fasth3-f201/t1716 does not exist on f201 (nor under /srv/ltx/smarton): nothing removed.
- Closed: 8762, 8763, 8823, 8832, 9730. Still in place on f201: bin/job1597.sh (the current job body) with
  job1597.sh.pre-t1668, READY, tasks 1609, 1667 and 1707's files (not this task's).
- Nothing is left to do for this task.
