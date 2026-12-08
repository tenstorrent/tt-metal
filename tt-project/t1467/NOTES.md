# FastH3 task 1467: Beanfield device lane on yyz2-d35u08 through tt-buddy's broker

Follows task 1452 (the direct lane under our own claim; its notes: `tt-project/t1452/NOTES.md`). This task hands the
claim back, waits for tt-buddy's broker on the box, then proves the lane through that broker with the same twin clip
and posts the job line. Scripts and notes only: nothing here goes to ltx-rt.

## State after run 5375 (2026-12-07 17:40 PST)

Step 1, `release`: done.
- Holders check 17:34 PST 12-07 (read only, shared lock): `holders: none`, 33 chip entries, 8 DONE files, our job lock
  on the box free. `ttp lock --probe yyz2-d35u08`: free. Last FastH3 device job on the box: clip c1, 16:50-16:56 PST;
  last fetch 17:04-17:06 PST.
- Claim released with tt-buddy's own tool, `box-claim yyz2-d35u08 FastH3 --release`, at 17:34:46 PST 12-07
  ("released yyz2-d35u08 for FastH3"; `box-claim --list` is empty).
- Reply to tt-buddy's note 596b3066023e2576: our note 89e97c0c578a2c8f. It asks when the broker is on the box, which
  call to use, whether the broker keeps the chips open between jobs, and whether it reads Quad's box-status row.
- Note to Quad: 48f4286c81c09a7c (direct jobs ended, later ones come through tt-buddy's broker).
- Nothing on the box was changed. The folder `/mnt/raid/smarton/fasth3-dev1452` (212 G) stays; ledger entries 7948 and
  8000 (they end 2026-12-10) stay open.

Step 2, the wait: `bash tt-project/t1467/probe1467.sh` (model-free, read only). It passes once tt-buddy's list
(`/home/smarton/tt-buddy-work/tt-project/state/free-device-boxes.json`) gives the box `broker` true or `device_route`
"broker", or once the cap 21:00 PST 12-07 has passed. At 17:37 PST the list said: broker false; Quad's row says no
(a Quad run.sh process on the box since 17:30 PST).

## Next run

If the probe passed on the cap with no broker: hand back what tt-buddy's records say (its list entry for the box, its
task 4455, any reply to note 89e97c0c578a2c8f); the coordinator decides about yyz2-d26u02. Start nothing on the box.

If the broker is on (step 3):
1. Read tt-buddy's reply (the call to use, whether its broker reads Quad's row, whether it holds the chips open).
   On yyz2-d26u02 the call is `/usr/local/bin/tt-device-mcp run-bg [-w DIR] [-e ENVFILE] [-t S] <command>`, then
   `status` and `logs`; one job at a time. A job that returns 0 gets no check; a job the broker has to kill gets a
   device reset from the broker: our job must end by itself well inside `-t` and return 0.
2. Copy 1452's scripts into this folder under new names (never edit `tt-project/t1452`): gate, start, run, fetch, cmp,
   final. What must change:
   - gate: no `claimed_by == "FastH3"`; instead Quad's row yes (unless tt-buddy says the broker reads it) and
     tt-buddy's list `device_route` "broker" with `device_jobs` true.
   - job line: the device command goes to the broker on the box, about
     `tt-device-mcp run-bg -t 600 'bash /mnt/raid/smarton/fasth3-dev1452/bin/job1452e.sh clip TAG 540 PLAN; rc=$?; echo rc=$rc; [ $rc = 7 ] && exit 0; exit $rc'`
     (exit 7 is job1452e.sh stopping on its own time, no fault). At most 570 s of device work, `-t` at most 600.
   - `job1452e.sh` on the box (`$T/bin/`) stops with exit 4 when a process holds `/dev/tenstorrent`: if the broker
     keeps the chips open or masks devices for a job, a copy under a new name in `$T/bin/` needs that look changed
     (files only under /mnt/raid/smarton). Its `env -i` drops the broker's variables: pass on what the broker sets.
   - the wait reads the broker's job row (`tt-device-mcp status`), not a file of ours.
3. `df /mnt/raid` on the box first (670 G free at 17:36 PST by tt-buddy's list). Every call that touches the box:
   `ttp lock yyz2-d35u08 -- ...` (`--shared` for reads). Make no ssh call in the 2 minutes before tt-buddy's list is
   written (:00, :10, ...).
4. Twin clip: plan `ex4fl-10-f4-eu-s44`. The blx04 twin: `/home/smarton/fasth3/data/t1452/twin.npz`, whole frame file
   sha256 01dc79d6e15911a1, record latent_sha256 aaceb484c11d1c71, 243 frames, 4 forwards, euler. 1452's rows for the
   direct lane: `/home/smarton/fasth3/data/t1452/final.out`. Compare frames 0, 8, 24, 120, 240, the whole file's
   sha256 and the record fields, and open the crop pair.
5. Step 4: post `ROWS lane beanfield broker` (at most 2 parts, each under 1,100 characters): job line, fetch line,
   the twin's result, the limits, what is staged, what a task copies first. Then hand off done.

Limits that hold throughout: no reset of any kind, no power or setting change, hugepages as they are, files only under
/mnt/raid/smarton or /home/smarton on the box, never 1200, at most 570 s of device work a job, a chip error means
stop, leave, tell Quad and tt-buddy. Seconds read on the box are that box's and never set beside blx04 rows.
