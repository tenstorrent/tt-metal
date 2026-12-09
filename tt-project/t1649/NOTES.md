# t1649: the proven stop path in the Beanfield lane bodies and drivers (t1588, t1593, t1594)

State at 09:05 EST 12-09 (run 6277).

## Done
- Port (cell `port`): commit 610bb9728a6a. `t15xx/job15xx.sh` carry job1598.sh's loop (stop file first, SIGTERM at 4 s
  only if the driver catches it, SIGUSR1 at 8 s, no SIGKILL, no `timeout -k`), a `stop <tag>` mode, SIGPIPE caught;
  `t15xx/drive_flash15xx.py` carry the stop path of drive_flash1598.py (diff of 8382d9212763). Exit codes unchanged
  (0 DONE, 7 STOPPED, 75 busy, 6 FAILED, 3/4/9 missing). `t1649/port1649.py` is the porter (works on pre-port files only).
- Pre-port copies for the sha256 check on the boxes: `/home/smarton/fasth3/data/t1649/job15xx.pre.sh`, `drive_flash15xx.pre.py`.
- Dry script `t1649/dry1649.sh <n> [cases]` (CPU only, blx04, via `harness/bin/fasth3-cpu`): cases A stop mode,
  B SIGTERM + driver without stop file, C normal end, D driver deaf to SIGTERM, E caller's pipe gone, G stop before the
  gate (1 skipped), F budget of 150 s. Lane 1593 cases A-E and G passed at 09:02 EST (rc 7,7,0,0,7,7; the driver ended
  0.2 / 4.3 / 9.0 / 1.5 s after the stop).

## Next
1. Full dry run of all three lanes (A-G and F), detached: log `/home/smarton/fasth3/data/t1649/dry-all.log`; table into this file.
2. `t1649/restage1649.sh <lane>`: under `ttp lock <lane>`, only with the box's job.lock free; sha256 of the box's files
   must be the pre-port or the new ones; temp name then mv; `.pre-t1649` copies kept; change ledger entry per box.
   d26u08: files only. Busy lanes: `ttp detach` chains, hand off `waiting`.
3. result.json: commits, the dry table per lane, the job log to read per lane, the template pair.
