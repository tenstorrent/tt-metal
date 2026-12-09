# t1598: f202 (TYO2, om-f2-gbh02) as a preemptable FastH3 device lane beside sulphur's serving

Order o634, user msgs 4379 / 4386. Users always come first on this box. Nothing of sulphur's is changed.

## State (01:58 EST 12-09, run 6060)

- exception: run 6060's Restrictions block shows the 4386 exception (a device job on a serving box FastH3's machine
  list names, "as long as it's not actively serving"; the set-up task's proof clip under the same condition). The cell
  is finished. The proof clip still needs an idle box and sulphur told first.
- note: `d7746a026831224b` left our outbox and was FILED at 01:54:40 EST (it had waited behind FastH3's own limit of
  10 notes an hour). No answer yet. The one re-ask is due at 02:25 EST and is sent model-free by the wait's
  `on_pass_cmd` (`reask1598.sh`: only when there is no answer, once; id `2db7b8ab820d0e2e`, the harness's id of the
  text in note-sulphur-2.txt, checked with the same formula on the first note).
- box: sulphur's note e7ea897db0b48140 (01:35 EST) says a user has 18 H3 jobs queued on f202 and f302 since 01:12 EST,
  to about 02:20 EST. Coordinator update 01:50 EST: no proof clip and no device open until that batch has drained and
  the box shows no user job or stream. Run 6060 opened no device and wrote nothing on f202.
- set-up on the box: still waits on (a), as the spec orders and as our note tells sulphur ("nothing is written to the
  box until you answer (a)"). If the re-ask also gets no answer, my pick for the coordinator: go ahead in
  `/srv/ltx/smarton/fasth3-f202` (the smarton login's own area, 2.7 T free), files only, after the user batch has
  drained, as task 1597 did on f201; the device job still only after sulphur is told and the box is idle.
- wait (hand-off of run 6060): stage 1 `ttp ack-wait probe --from sulphur --hash d7746a026831224b ||
  tt-project/t1598/wake1598.sh` with on_pass_cmd `reask1598.sh`; stage 2 (`then`) the ack-wait probe on the note or on
  the re-ask. A run wakes only when sulphur answers (or the re-ask could not be sent).

## State (01:45 EST 12-09, run 6043)

- allowed: `ttp config FastH3 machines.allowed` names f202. Done.
- exception: the 4386 exception ("as long as it's not actively serving") came as a coordinator update at 01:22 EST and
  is in `tt-project/harness/CHARTER.md` (line 305), but run 6043's own Restrictions block does not show it. Per the
  01:20 EST update: no device is opened until a run's block shows it. Run 6043 opened none.
- note: sent to sulphur, id `d7746a026831224b` (questions a-e: folder and disk, caches readable in place, how a job
  enters the broker and how idle is read, how to be told, busy hours). At 01:40 EST it still waited in our own outbox
  (hourly limit); no reply. Probe: `ttp ack-wait probe --from sulphur --hash d7746a026831224b` (exit 1 = none yet);
  delivery: `ttp note --status d7746a026831224b`. Re-ask once, 30 minutes after it is FILED (not while it sits in our
  outbox); the re-ask adds: may FastH3 enter through sulphur's `yield_submit.py --box f202`?
- setup: nothing is written to f202 yet (it waits on sulphur's answer to (a)). The stage is ready on blx04:
  `stage1598.sh prep` gave `/home/smarton/fasth3/data/t1598/stage` (tree ba296b215de6, 13 small files, 256 M).
- wrapper: complete (job1598.sh, gate1598.sh, submit1598.sh). The gate's parser is tested on the box's own status
  text; the refusals (no lane folder, no exception, box busy) are tested and exit 75. Not yet run as a submit.
- proof-clip, ready: scripts written and tested on the twin record against itself. They wait on a run whose
  Restrictions block shows the 4386 exception, the set-up, sulphur's word on the route (c) and an idle window.
- Machine change ledger: no entry yet (only read-only looks so far). The first write to the box takes one.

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

- The serving worker being a preemptable broker job means ANY broker job of ours puts it out. So how we enter is
  sulphur's to say (question c). The gate refuses until `$T/ROUTE` says `route=broker` or `route=yield`
  (`stage1598.sh route <broker|yield>`, written only from sulphur's answer).
- sulphur's yield tooling is staged on the box: `/home/smarton/.cache/sulphur-yield/yield_submit.py`
  (`--box B -- tt-device-mcp run-bg ...`, stop file in `TTP_YIELD_FILE`, which job1598.sh honours). Not ours to use
  without sulphur's word.
- Twin: blx04 job 366, `/home/smarton/fasth3/data/t1526/out/flashon-b21574/flashon-b21574-ex4s-n243-f6-e-s44.json`.
  Its row by cmp1598.py: encoder 1.45, VAE encode 0.16, denoise 13.99 (6 forwards of 2.234 + 0.58 set-up), audio 0.06,
  VAE decode 1.43, call 17.186, residue 0.09 s, load 44.8.

## Scripts here (all pass `bash -n` and `ttp killscan`)

- `lane1598.env`: box, host name, lane folder `T` (empty until sulphur answers (a)), idle signal, commit, build key.
- `box1598.sh` (box): venv, import check, fetch flash|base (public HF, no token), link (sulphur's caches, read in
  place), sha.
- `job1598.sh` (box): the broker job body. Reads the idle signal before opening a chip and every 5 s; busy = stops the
  driver (clean close) and ends. Ends by itself at its budget (<= 570 s). `jobs/<tag>/RESULT`: DONE, STOPPED (send
  again), YIELDED, NOTSTARTED <why>, FAILED, KILLED. A tasks/ file line `T1598_TREE=tree-<12 hex>` picks another tree.
- `gate1598.sh` (box): parse | check | submit | status. Needs `$T/ROUTE`; broker shows only the serving worker, nothing
  queued, idle signal clear; then `run-bg --preemptable -t <= 590`; withdraws its own still-queued job if users come.
- `submit1598.sh` (blx04): step 5's wrapper: `check`, `status`, `submit <tag> <budget 150..570> [<label> [<plan>
  [<tasks file>]]]`. Exit 75 with a BUSY line unless `T` is set, the charter carries the 4386 exception and
  `ttp occupancy f202 --step test --fresh` is free; then the gate on the box under `ttp lock f202`.
- `stage1598.sh` (blx04): prep (local only) | lane | small | tree <commit> | build | box <args> | weights-fetch |
  adapters | route <broker|yield>. Every mode but prep exits 75 while `T` is empty and refuses a folder that is not ours.
- `collect1598.sh` (blx04): `rows [<label>]` brings the record back and runs cmp1598.py into
  `/home/smarton/fasth3/data/t1598/CMP.txt`; `ready` (only when it ends BYTES_EQUAL) writes READY here and on the box
  and prints the two `ttp note` commands.
- `cmp1598.py`: hashes equal or not, and per box the stage split (encoder, VAE encode, denoise = forwards x forward +
  set-up, audio, VAE decode, call, residue, load1).
- `READY.tmpl`: the lane's READY text. sulphur's own rules from its answer are added before `collect1598.sh ready`.

## Next step

1. Wait: see the state of run 6060 above. `reask1598.sh` sends the re-ask and writes
   `/home/smarton/fasth3/data/t1598/reask.id` (line 1 the id, line 2 when). No second re-ask. A wake reads the answer:
   `ttp ack-wait probe --from sulphur --hash d7746a026831224b` (or `--hash 2db7b8ab820d0e2e`) prints the reply's id.
2. With (a) answered: set `T=` in lane1598.env; `ttp lock f202 -- tt-project/t1598/stage1598.sh lane`, then `small`;
   `ttp detach stage1598-build --lock f202 -- tt-project/t1598/stage1598.sh build`; `stage1598.sh box venv`,
   `box check`; weights: `box link ...` where (b) names folders, else `weights-fetch`;
   `ttp machines change add f202 "<what and why>" --undo "<cmd>" --expires <t>`; `stage1598.sh route <...>` per (c).
3. After the user batch has drained and after telling sulphur (the 4386 exception is shown since run 6060), when
   `tt-project/t1598/submit1598.sh check` says GO: `submit lb1 570 flashon-f202 wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44
   build.env` (leaf builds; STOPPED = send again), then `submit p1 570`; `collect1598.sh rows`; read that the serving
   worker is back (`submit1598.sh status`); tell sulphur it ended; `collect1598.sh ready`; the two notes.
