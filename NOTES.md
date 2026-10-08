# t252 — neighborhood_sdpa: hash query_chunk_bricks and shard_origin

Fix: c94a7de97e6 (on be5d1bc045a = origin/ttp/t48-ltx25-integrated). Test extended in the same commit.

## Device evidence (blx01, driver started 2026-10-08 02:44 UTC, pgid 1430168)
Driver: /var/tmp/fasth3/t252/drv/driver252.sh (copy in tmp/t252/). Log: drv/driver.log. Marker: drv/driver.marker
("T252_DRIVER_DONE stage=done rc=0 jobs=..." on success). Steps, one broker job at a time:
1. build /var/tmp/fasth3/t252/b (worktree of /var/tmp/fasth3/t48) at be5d1bc045a (pre-fix)
2. job P: fixed test file against the pre-fix build -> expect PRE_FIX_RC=1 (cache-entry assert)
3. checkout c94a7de97e6, incremental rebuild
4. job T: test on the fixed build -> POST_FIX_RC=0
5. job D: default DiffVAE decode seed 0 -> md5 vs t246 approx arm (host-noise yuv 6bb1b3ca..., device-noise
   13802b012e19cf652be8d9c88cdd9316, 3.381 s)

## Next step on wake
Read driver.log (job ids, P/T/D lines, MD5 lines, any DROP lines). Check outP/run.log shows the
`entries ==` assert failing (not another error). Then: ttp checks; land c94a7de97e6 via a -land branch off
origin/ttp/t48-ltx25-integrated + ttp push --detach; remove /var/tmp/fasth3/t252/b
(`git -C /var/tmp/fasth3/t48 worktree remove --force /var/tmp/fasth3/t252/b`); write result.json.

## 2026-10-08 light wake
Driver finished rc=14 at md5 stage. Jobs P:903, T:906, D:910 all exit 127 in 0 s: driver calls
/var/tmp/fasth3/t252/drv/run247.sh (missing) instead of run252.sh. No device evidence yet; builds at
both revs exist (t252/b, logs build_*.log). Next: fix the script name in driver252.sh, skip rebuilds
if possible, relaunch, wait. No drops.

## 2026-10-08 03:09 UTC relaunch
Fixed run247 -> run252 in driver252.sh, relaunched (driver pid 1670390; old marker kept as driver.marker.run1).
Rebuild at be5d1bc045a done 03:10 (incremental); waiting for blx01 broker (another smarton job running).
Wake when /var/tmp/fasth3/t252/drv/driver.marker exists, then follow "Next step on wake" above.

## 2026-10-08 09:12 UTC relaunch2
blx01 rebooted (tray-4 drop, ~05:00 UTC); driver died at 03:18 while waiting on fsm=recovering, before any
P/T/D submit (no marker, nothing re-queued). Relaunched on g15blx01 (pgid 1040190). P = broker job 979 queued
behind ltx-host 978. Wake on /var/tmp/fasth3/t252/drv/driver.marker (host g15blx01).
