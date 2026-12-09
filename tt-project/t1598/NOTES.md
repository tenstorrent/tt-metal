# t1598: f202 (TYO2, om-f2-gbh02) as a preemptable FastH3 device lane beside sulphur's serving

Order o634, user msgs 4379 / 4386. Users always come first on this box. Nothing of sulphur's is changed.

## State (01:30 EST 12-09, run 6043)

- allowed: `ttp config FastH3 machines.allowed` names f202. Done.
- exception: the 4386 exception ("as long as it's not actively serving") came as a coordinator update at 01:22 EST and
  is in `tt-project/harness/CHARTER.md` (line 305), but run 6043's own Restrictions block does not show it. Per the
  01:20 EST update: no device is opened until a run's block shows it. Run 6043 opened none.
- note: sent to sulphur, id `d7746a026831224b` (questions a-e: folder and disk, caches readable in place, how a job
  enters the broker and how idle is read, how to be told, busy hours). At 01:30 EST it still waited in our own outbox
  (hourly limit); no reply. Probe: `ttp ack-wait probe --from sulphur --hash d7746a026831224b` (exit 1 = none yet).
  Re-ask once, 30 minutes after it is FILED (not while it sits in our outbox).
- setup: nothing is written to f202 yet. It waits on sulphur's answer to (a). Then set `T=` in `lane1598.env`.
- wrapper: scripts in this folder (see below). Not yet run against the box.
- proof-clip, ready: wait on the exception in a run's block, the set-up, and an idle window.

## f202 facts (read-only looks, 01:15-01:26 EST)

- Ubuntu 22.04.5, login smarton (sulphur's files are the same account), 32 chips, uv, python3.10, rsync, zstd, flock.
- `/srv/ltx` 7.0 T, 2.7 T free; `/srv/ltx/smarton` exists; our pick for the lane: `/srv/ltx/smarton/fasth3-f202`.
- An ssh session there runs on CPUs 16-31,48-63 (the serving worker has the others).
- Broker: `/usr/local/bin/tt-device-mcp` (run-bg, status, kill). The serving worker is itself broker job (525 then),
  owner `ltx-host`, `[PREEMPTABLE 25min]`, command under `/opt/ltx-server-releases/`.
- User jobs are in sulphur's own queue, not the broker's. sulphur's idle signal:
  `/home/sulphur/ltx-server/deploy/host/ltx-idle-check` (exit 0 = no stream hold, no job running or pending).
  At 01:22-01:26 EST it said busy (2 running, 13-17 pending) while `ttp occupancy f202 --step test` said free:
  occupancy alone is NOT the idle signal. The wrapper needs both.

## Scripts here

- `lane1598.env`: box, host name, lane folder `T` (empty until sulphur answers), idle signal, commit, build key.
- `box1598.sh` (box): venv, import check, fetch (public HF, no token), link (sulphur's caches, read in place), sha.
- `job1598.sh` (box): the broker job body. Reads the idle signal before opening a chip and every 5 s; busy = stops the
  driver (clean close) and ends. Ends by itself at its budget (<= 570 s). RESULT line in `jobs/<tag>/RESULT`.
- `gate1598.sh` (box): gate + submit in one session: broker shows only the serving worker (past its preempt limit),
  nothing queued, idle signal clear; then `run-bg --preemptable -t <= 590`; withdraws a still-queued job if users come.
- `submit1598.sh` (blx04): step 5's wrapper. Refuses (75) unless the charter carries the 4386 exception and
  `ttp occupancy` is free; then the gate on the box under `ttp lock f202`.
- `stage1598.sh` (blx04): small | build | venv | weights. Refuses while `T` is empty.
- `collect1598.sh`, `cmp1598.py`: record back, compare with blx04 twin (job 366), read that serving has the box back.

## Next step

1. Probe the reply. No reply 30 min after filing: one re-ask.
2. With (a) answered: `T=` in lane1598.env; `ttp lock f202 -- tt-project/t1598/stage1598.sh small`; build by
   `ttp detach stage1598-build --lock f202 -- tt-project/t1598/stage1598.sh build`; venv; weights (link where (b)
   names folders, else fetch); `ttp machines change add f202 ...`.
3. Only in a run whose Restrictions block shows the 4386 exception, after telling sulphur, in an idle window:
   leaf-build job(s) (`tasks/build.env`), then the proof clip; collect; tell sulphur it ended; READY.
