# Task 1674: undo FastH3's old files on f201 (state of 14:04 PST 12-16)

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

## Next (only once the record is closed and `ttp occupancy f201 --step test` passes)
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
