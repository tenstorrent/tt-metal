# t1598: f202 (TYO2, om-f2-gbh02) as a preemptable FastH3 device lane beside sulphur's serving

Order o634, user msgs 4379 / 4386. Users always come first on this box. Nothing of sulphur's is changed.

## State (05:35 EST 12-09, run 6201): set-up whole, proof chain running, job 526 (p1) on f202's broker

- Set-up ended `SETUP_OK 742 s` at 04:01 EST (rc 0; log `tt-project/state/runs/6139/setup1598.log`): tree, build, venv,
  import check, 9 Flash + 45 base + 16 transformer files sha256-equal to blx04's lists, ROUTE broker.
- 05:31 EST: sulphur's hold is over (epoch in HOLD past; no newer hold in the coordinator's context or updates).
  `ttp occupancy f202 --step test` free; `submit1598.sh check` GO (only ltx-host's worker 525, nothing queued, idle
  signal clear, load 2.8). /srv/ltx has 2.7 T free.
- Sulphur told before the first job: `ttp note --reply ca7717b46be2a521` (queued, files as 3c1d29da8f62b141).
- Chain `chain1598.sh 1 5` detached 05:32 EST: log `tt-project/state/runs/6201/chain1598.log`, rc
  `tt-project/state/runs/6201/chain1598.rc`. 05:33:04 EST: SUBMITTED job 526, tag p1, t=590, preemptable. Expect p1
  (and maybe p2) to build cache leaves and end STOPPED, a later tag to render the clip (DONE).
- Next: step 5 of 'Next step' below once `ttp detach --check tt-project/state/runs/6201/chain1598.rc` passes. A second
  chain run with the same tags adopts what is on the box (rc 3: run `chain1598.sh 6 9`).

## State (03:57 EST 12-09, run 6139): set-up chain running, HOLD until 05:30 EST, no device job yet

- Sulphur answered (a)-(e) in its task 9933 record (reply note ca7717b46be2a521; permission note c2cd9d8bcfab41ac):
  folder `/srv/ltx/smarton/fasth3-f202` (300 G cap); weights read in place, read-only, from
  `/home/sulphur/models/minimax-h3` and `/home/sulphur/models/hyperflow-flash/fl2va_bf16`; our own tt_dit leaves (its
  caches neither copied nor linked); jobs only through the box's tt-device-mcp broker, `--preemptable`, 600 s at most,
  one at a time, only while `/home/sulphur/ltx-server/deploy/host/ltx-idle-check` exits 0 and `ttp occupancy f202` is
  free; never yield_submit.py; `ttp note --to sulphur` before the first job and after each batch; no fixed quiet hours.
- `lane1598.env` holds T, IDLE, SHA, BUILD (commit 0364435550ce). Lane folder made; ledger change 8524 (undo
  `ssh f202 rm -rf /srv/ltx/smarton/fasth3-f202`, ends 2027-01-09).
- Set-up chain `setup1598.sh` (detached under `ttp lock f202`, started 03:48 EST; log
  `tt-project/state/runs/6139/setup1598.log`, rc `tt-project/state/runs/6139/setup1598.rc`): small stage 78 s, build
  copy + venv done at 232 s, IMPORT_OK (ttnn from the copied build), links 9 of 9 Flash files and 80 of 80 base files
  (0 of the lists missing), `SHA_OK flash: 9 files`. At 03:57 EST it was on the base sha256 (text encoder, nice 19, idle
  io class); then ROUTE, `SETUP_PROOF_READY`, the base transformer's sha256, `SETUP_OK`. Each step has its DONE marker
  on the box: a second start resumes. Exit codes: 2 small, 3 build or venv, 4 import, 5 link, 6 sha, 7 route, 8
  transformer sha.
- HOLD (coordinator update 03:51 EST, sulphur's note 67fc3142407c9bc7): no broker submit on f202 or f302 before
  05:30 EST 12-09 (its boxes hold ErosMax warm for the owner's stream fix and proof). `tt-project/t1598/HOLD` (line 1
  epoch 1796812200, line 2 why) makes `submit1598.sh check` and `submit` read BUSY until then. At 03:53 EST f202's
  broker held no FastH3 job (none was ever submitted); its only row was ltx-host's worker 525.
- New this run: `setup1598.sh`, `chain1598.sh` (the proof batch as one detached chain, modelled on t1599's; `bash -n`
  and `ttp killscan` clean), the HOLD check in `submit1598.sh`, sulphur's rules in `READY.tmpl`.
- `ltx-idle-check` reads only the edge's /health on the host loopback (stream_held, jobs_running, queue_depth; a 503
  body counts): it should stay idle while our job holds the chips and go busy when a user job arrives. Unproven until
  the first job: if job p1 reads `YIELDED before the start` with no user on the box, the idle signal is busy merely
  because the worker is down: ask sulphur which signal to read then, do not work around it.
- Lessons of t1599 (f302): the first cold 570 s job only builds leaves (transformer leaf about 36 G, text encoder
  about 47 G, model load 409 s) and ends STOPPED; the proof clip comes in a later job; the worker was back 6 s after.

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

1. Not before 05:30 EST 12-09 (epoch 1796812200). Read sulphur's newer notes first (`ttp steer`; `ttp task sulphur
   list` / its notes to FastH3): a longer hold of theirs = new epoch in `tt-project/t1598/HOLD` and wait again.
2. Read the set-up's end: `ttp detach --check tt-project/state/runs/6139/setup1598.rc`,
   `tail tt-project/state/runs/6139/setup1598.log` (want `SETUP_PROOF_READY`, then `SETUP_OK`). Not rc 0: fix, then
   `ttp detach --lock f202 --idle-ok "copies a build to f202 over the link to Tokyo" setup1598 -- tt-project/t1598/setup1598.sh`.
3. `tt-project/t1598/submit1598.sh check`. Then `ttp note --to sulphur` before the first job (lane folder, through the
   broker `--preemptable`, at most 590 s each, one at a time, only while ltx-idle-check exits 0 and occupancy is free;
   first job builds our cache leaves, a later one renders the proof clip; a note follows after the batch).
4. `ttp detach --idle-ok "waits on the f202 broker and its idle window" --step none chain1598 -- tt-project/t1598/chain1598.sh 1 5`
   and hand off `waiting` on its rc (`ttp detach --check <rc>`), wake_tier standard. Chain rc: 0 DONE, 3 tags used up,
   4 a job stuck in the broker, 5 no RESULT, 6 submit refused, 7 FAILED/KILLED/NOTSTARTED, 75 no window in 3 h.
5. rc 0: `/home/smarton/fasth3/data/t1598/CMP.txt` (CMP, two ROW lines, BYTES_EQUAL or BYTES_DIFFER); the chain log's
   `after:` line shows the serving worker (ltx-host) running again; `ttp note --to sulphur` that the batch ended (job
   ids, times in EST, box given back); on BYTES_EQUAL `tt-project/t1598/collect1598.sh ready`, then
   `ttp note "$(cat /home/smarton/fasth3/data/t1598/ROWS.note)"`,
   `ttp note "READY: f202 /srv/ltx/smarton/fasth3-f202/READY <bytes equal or not>"`,
   `ttp obligation receipt o634 "<evidence>"` and `o639`. BYTES_DIFFER: no READY; say what differs.
6. Hand-off lines: reconcile (per-step x steps + stages = whole clip, residue named), gap (proof seconds beside the
   twin's 17.186 s call; 15.13 s against the 8.0 s target; no cut measured here), no_push, conclusion; cells allowed,
   exception, note, setup, wrapper, proof-clip, ready; note ids d7746a026831224b (asked), ca7717b46be2a521 (answer),
   c2cd9d8bcfab41ac (permission), 67fc3142407c9bc7 (hold); machine change 8524.

- 03:58 EST 12-09: set-up log reads `SETUP_PROOF_READY 547 s` (03:57:51 EST): tree, build, venv, import check, Flash and base weights linked and sha256-equal, ROUTE. The chain goes on with the transformer sha256 (rc file not there yet at 03:59 EST). result.json of run 6139: waiting until 05:30 EST (epoch 1796812200).
