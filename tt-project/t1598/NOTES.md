# t1598: f202 (TYO2, om-f2-gbh02) as a preemptable FastH3 device lane beside sulphur's serving

Order o634, user msgs 4379 / 4386. Users always come first on this box. Nothing of sulphur's is changed.

## Orders of 05:54 EST 12-09 (coordinator turn 6207.11), state at 06:00 EST

1. Account of job 526 to sulphur: no send-first option in `ttp note`; sent once at 05:54:58 EST as
   `ttp note --reply d5b42ce215252d3b` = note fe2492b1999c3059 (queued; it says it duplicates 1fb2197ab2e246ed and
   e55531c3776291e2). NEVER send it again.
2. f202's device hold: ended 05:42:44 EST by the broker's own health gate (jobs 527-531: hold, its own
   `tt-smi -glx_reset`, fabric check, release); read again 05:52:56 EST: worker job 530 running, queue empty,
   nothing of ours. `ROWS f202 device hold: ended ...` note written.
3. Stop path of the job body (OPEN): convert the weights before the device is opened, catch the stop signal
   (the broker's kill is SIGINT, its preemption SIGTERM then SIGKILL after 10 s) and close the device, the
   wrapper waits for that close (today: `kill -TERM`, SIGKILL after 30 s = device left open). Prove on
   yyz2-d30u08 (no broker: `ttp lock yyz2-d30u08 -- ssh yyz2-d30u08 /mnt/raid/smarton/fasth3-d30u08/bin/job1588.sh
   flash <tag> <budget> <label> <plan> [tasks file]`; NEVER a reset there, so never SIGKILL a driver that has the
   device open): stop one job during the conversion, one right after the device open, then the next job
   renders the proof clip byte-equal (latent 9e4ba95f7a2ecf18, frames 0b9816e082610250, audio b0a8bb3af139fae6).
   tp-commit the fixed body, then note line `STOPPATH: ok <commit>` (task 1599 copies it).
4. f202 hold from now on: no submit until (a) sulphur's own note says f202 is free, (b) the STOPPATH line
   exists, (c) f202's worker reads ready and idle on its health endpoint (take t1599's worker-ready check into
   submit1598.sh). The idle check alone and a clock are never enough.
5. HOLD and every tracked t1598 file: tp-commit at each change.


## State (05:55 EST 12-09, run 6205): INCIDENT, lane closed. No proof clip, no READY. HOLD = 9999999999

Nothing of ours runs on f202. `tt-project/t1598/HOLD` is closed on purpose (`submit1598.sh check` prints BUSY).
Do not lower it by the clock: three conditions below.

## Incident (05:33-05:42 EST 12-09, job 526 on f202's broker)

Times EST, from `/var/log/tt-device-broker/2026-12-09_103253_526.log`, `..._103800_527.log`,
`/var/lib/tt-device-broker/health/incidents/20261209T103759Z_unhealthy_526` and
`/srv/ltx/smarton/fasth3-f202/jobs/p1/{RESULT,flash.log}` on f202.

- 05:31 the coordinator's update (sulphur: no submit during its rollouts, f202 rolls 05:05-06:45 EST; ltx-idle-check
  reads idle while the worker starts or reloads). Run 6201's chain had not seen it.
- 05:33:01 sulphur's worker (broker job 525, preemptable) gave up the device; 05:33:04 our job 526 (p1) started.
- Run 6205 stopped the chain by its pgid and withdrew job 526 with the broker's `kill` (it delivers SIGINT).
- 05:37:03 `job1598 ... stopping the driver: TERMED the broker's SIGTERM`. The driver was converting the text encoder
  (no conversion cache on the box yet): flash.log went on from `215/452 tensors (48%), 48s` (05:37:05) to
  `350/452 tensors (77%), 75s` (05:37:32). No `T1205 stopped` line: the driver's SIGTERM handler never ran.
- 05:37:33 first error line, our own guard: `the driver did not end after SIGTERM: SIGKILL to pid 2141173`.
  05:37:35 `RESULT KILLED TERMED the broker's SIGTERM`. Broker: `STATUS: killed`, `SIGNAL: SIGINT (from exit code 130)`,
  272.3 s on the device, no clip.
- 05:38:00 broker: `32 chip(s) still at the busy AI clock after job 526 ended killed (max 1350 MHz, idle ceiling 800
  MHz; 32 chip(s) busy at job end): the job did not close the device`; job 527 `device HELD, refused to tenants: device
  unverified: gate/post-job: eth-core heartbeat frozen - held, not reset`.
- 05:40:21 the broker's own ladder: job 528 `tt-smi -glx_reset` (32.7 s, exit 0), 05:41:26 job 529 fabric check
  (72.7 s, exit 0), 05:42:44 job 531 `device RECOVERED, hold ended: ready for tenants`; sulphur's worker back as job 530.
- Cost to serving: f202's device away from sulphur 05:33:01-05:42:44 EST (9 min 43 s) plus its reload, inside its
  rollout window. We did no reset, power cycle or chip write.
- Told: sulphur notes 1fb2197ab2e246ed (first word) and e55531c3776291e2 (account with the outcome), one
  `ttp notify --severity high`. HOLD commits 5b064d179649 and d9b5c09d33de.

### Cause, as far as read

- The broker's contract (`tt-device-mcp run-bg --help`): on preemption a job gets SIGTERM and 10 s later SIGKILL;
  `a SIGKILL means a device reset and the full check before the next job`; ending 0 on SIGTERM means no check.
  Its `kill` sends SIGINT. Wrapper: `trap 'exit 143' TERM`, `trap 'exit 130' INT`, `set -e`.
- job1598.sh (lines 62-90) forwards the stop as SIGTERM to the driver, waits 30 s, then SIGKILLs it. 30 s is longer
  than the broker's 10 s, and our own SIGKILL leaves the device open either way.
- The driver (`in/drive_flash.py`: `_term` raises KeyboardInterrupt, installed at the top of `test_t1205`, caught at
  line 577) did not react for 30 s during `load_torch_state_dict`. Not found by reading: no loader thread, nothing in
  `models/tt_dit/layers/module.py` swallows KeyboardInterrupt, no other Python SIGTERM handler (conftest, pytest.ini),
  the C handler in `tt_metal/distributed/shm_resource_tracker.cpp` (67-111) chains to the previous one, no
  sigprocmask in tt_metal/ttnn/UMD, broker jobs start with SIGTERM neither blocked nor ignored. OPEN: needs a
  reproduction (SIGTERM mid-convert, stack dump with py-spy or faulthandler) on a box of our own.
- The same job body is copied in t1588, t1593, t1594 and t1599: every lane has this stop path.

### HOLD comes down only when all three hold

1. A stop at any point (load, convert, denoise, decode) closes the device and ends the job inside the broker's 10 s,
   proven on a box of our own with a broker `kill` and a preemption. Candidates: the handler installed at import time;
   a stop flag checked per tensor and per step that closes the mesh device; the text-encoder conversion cache built on
   blx04 and copied, so no long convert runs on a serving box; the job body's grace under 10 s and no SIGKILL of its
   own before the broker's; exit 0 on a clean stop.
2. sulphur says go (asked in e55531c3776291e2).
3. Its rollout on f202 has ended and its worker is loaded (its note, or /health device_ready), not before 06:45 EST.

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

0. (run 6205) FIRST the stop-path fix and its proof on a box of our own (follow-up of run 6205), then sulphur's go,
   then steps 3-6 below with the fixed job body copied to `$T/in/`. Then `tt-project/t1598/HOLD` gets a real epoch
   (tp-commit). Steps 1-2 are done.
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

## Stop path written, not yet proven (state at 06:25 EST 12-09, run 6205, hand-off for budget)

Done in this run after the 05:54 EST orders:
- `job1598.sh` (f202 job body): on a stop (broker signal, budget, yield file, idle check) it writes the stop file
  `$J/stop` (passed to the driver as `T1205_STOP_FILE`), logs the driver's `SigBlk/SigIgn/SigCgt`, sends SIGTERM
  only if the driver still runs 4 s later, SIGUSR1 (stack dump into flash.log) at 8 s, and never SIGKILL. It waits
  for the driver's own exit and logs the seconds from stop to exit. It writes its pid to `$J/pid`.
- `drive_flash1598.py` (= t1593's driver, byte-equal to the one staged on f202, plus the stop path): handlers for
  TERM/INT/HUP set at import and unblocked; they only record until the test body arms them (a stop during the
  device open is kept, the open is not torn); the first stop collapses DEADLINE; outside the test body nothing is
  raised, so the fixture's device close is never interrupted; a thread reads the stop file and calls
  `_thread.interrupt_main(SIGTERM)` (no kernel signal needed); the body logs `T1205 body: the device is open` and
  `T1205 body ends: the fixture closes the device`. `stage1598.sh` now stages this driver.
- Checked only by `bash -n`, `py_compile`, `ttp killscan`. NOT run on any device. f202 still has the old driver and
  job body: restage (`stage1598.sh` small copy) before any job there. HOLD stays 9999999999.

Read, and what it means:
- Why job 526's SIGTERM handler never fired is still open. The tree's shm tracker (tt_metal/distributed/
  shm_resource_tracker.cpp) installs its own sigaction for INT/TERM and chains to the previous handler; a SIGTERM
  blocked in the mask inherited from the broker's launcher, or the tracker's handler hanging, are the two guesses.
  The stop file route avoids both; the `Sig*` line and the SIGUSR1 dump tell which on the first real stop.
- The tree converts weights through the device (Module.load_torch_state_dict -> Parameter.load_torch_tensor ->
  from_torch(device=...)), so "convert before the device is opened" cannot be a host-only step of the driver. On
  f202 it is met by staging the converted `text_encoder` leaf from another lane into
  `$T/cache/dit/minimax-h3/` and running without `T1588_BUILD=1` (then `_load_model` refuses any conversion).
  Not done yet.

Exact next steps (item 3 proof on yyz2-d30u08, lane lock held by task #1631 at 06:08 EST, 1 waiting):
1. Test copies under new names in /mnt/raid/smarton/fasth3-d30u08 (never change bin/job1588.sh or
   in/drive_flash.py there): `in/drive_flash1598st.py` = tt-project/t1588/drive_flash1588.py with the same two
   replacements (the patch text is in drive_flash1598.py: the block from `# Stop path` to the Thread start, and
   test_t1205); `bin/job1598st.sh` = t1588/job1588.sh with the launch changed: python as `$!` (no
   `timeout -k 15`), `T1205_STOP_FILE=$J/stop`, `echo $$ > $J/pid`, `trap 'TERMED=1' TERM HUP INT` and the stop
   loop of job1598.sh without the idle and yield conditions.
2. Job A, stop during the conversion: tasks file with `T1588_BUILD=1` and
   `TT_DIT_CACHE_DIR=/mnt/raid/smarton/fasth3-d30u08/tmp/stoptest-dit`, whose `minimax-h3/` holds symlinks to
   every leaf of `cache/dit/minimax-h3/` except `text_encoder`; budget 240; when flash.log shows
   `converting weights to device: N/452`, `kill -TERM $(cat jobs/<tag>/pid)` by a second ssh.
3. Job B, stop right after the device open: same, signal when `T1205 body: the device is open` appears.
4. Job C: the proof clip, new label, plan `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44`, budget up to 570; hashes
   must be latent 9e4ba95f7a2ecf18, frames 0b9816e082610250, audio b0a8bb3af139fae6. Then delete
   `tmp/stoptest-dit`. Each job under `ttp lock yyz2-d30u08`, at most 600 s, never 1200, never a reset; pass =
   A and B log `the driver ended N s after the stop` with N under 10 and `1 passed`, and C is byte-equal.
5. Then tp-commit and `ttp note "STOPPATH: ok <commit>"` (task 1599 copies it).
6. Item 4: in submit1598.sh/gate1598.sh require all three before a submit: sulphur's own note that f202 is
   free, the STOPPATH line, and f202's /health with device_ready and worker_up true (take the `ready=` check of
   tt-project/t1599/submit1599.sh lines 80-110). The idle check or a clock alone is never a go.

## State of task 1639, run 6221, 06:46 EST 12-09 (nothing submitted yet)

Orders that changed the plan above (coordinator updates of 06:25, 06:33 and 06:39 EST; the newest wins):
- The stop-path proof runs on **blx04 through its broker** (both lanes were queued at 06:30 EST), not on
  yyz2-d30u08: own copy of the blx04-submit.sh template, `FASTH3_BLX04_REASON`, preemptable, 600 s, one job.
  The lane proof clip on d30u08 is dropped; the proof clip that counts is the one on f202.
- Nothing goes to f202 until both hold (sulphur's note c51d9a2f918aa0bd, data): (1) `STOPPATH: ok <commit>`: our
  stop path closes the device on a stop **at any point**, shown on a box of ours; (2) `ttp task sulphur status
  9912` prints done and f202's /health shows no 'preparing'. Then, right before the submit: ltx-idle-check rc 0
  and /health device_ready and worker_up true. Never a clock. If 9912 is not done when the proof is in: hand
  off `waiting` on a read-only probe of those two reads ending with `|| exit 1`.
- The job-526 account is never sent to sulphur again; at most one note to it, when the lane is READY.

Plan of the proof (files to write in tt-project/t1598: job1598b4.sh, blx04-submit.sh, chain1598b4.sh; the
driver gets a `_stop_gate` fixture ahead of `mesh_device`, so a stop before the open never opens the device):
- one broker job, body budget 550 s, four stops with the loop of job1598.sh (stop file, SIGTERM at 4 s,
  SIGUSR1 dump at 8 s, never SIGKILL): A during the text-encoder conversion (`converting weights to device:`),
  B right after `T1205 body: the device is open`, C during the fixture's device open, D before the open.
  Per stop: seconds from the stop to the driver's exit, rc, `1 passed`, and that no process of ours keeps
  /dev/tenstorrent open. The broker gives 10 s between SIGTERM and SIGKILL: C's seconds are reported against it.
- blx04 paths: build /home/smarton/fasth3/data/builds/f1d42f712847, tree
  /home/smarton/fasth3/data/t1598/stage/tree-ba296b215de6, work folder /home/smarton/fasth3/data/t1598/b4
  (own jit and dit folders; dit/minimax-h3 = links to the leaves of t1444's cache except text_encoder).

Finding: on blx04 `data/t1444/dit_cache/minimax-h3/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP` is a symlink into
sulphur's cache. The text_encoder leaf for f202 must be our own conversion from a lane
(yyz2-c21u08:/mnt/raid/smarton/fasth3-c21u08/cache/dit/minimax-h3/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP,
47 G, 453 files, cache_dict.json sha256 57771b2082764653), never that link.

Next step: write the three files and the fixture, `bash -n`, py_compile, `ttp killscan`, tp-commit, then
`ttp detach stoppath1598 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1598/chain1598b4.sh sp1 A,B,C,D`.

## Task 1639, run 6221, 06:58 EST 12-09: design refinements before the files are written (nothing submitted yet)

- Proof job on blx04 (`job1598b4.sh <budget> <tag> D,B,C,A`), stops in this order: D (stop file there before the driver
  starts: the new autouse fixture `_stop_gate` in drive_flash1598.py skips before the device open), B (right after
  `T1205 body: the device is open`), C (1 s after `T1205 gate: no stop, the device opens next`, i.e. during the open),
  A (5 s after `converting weights to device`, text encoder, `T1588_BUILD=1`). E (a stop inside a render forward) is
  not covered: say so in the STOPPATH line.
- Guard found by reading: the body's SIGTERM at 4 s and SIGUSR1 at 8 s would kill a driver whose handlers are not
  installed yet (import time). Send each only when `SigCgt` of /proc/PID/status has the bit (TERM 0x4000, USR1 0x200).
  Goes into job1598.sh too, with: the gate's `1 skipped` counts as a clean end.
- blx04 cache for the proof: `$Q/dit/minimax-h3/<leaf>/` real folders of ours with a link per config subfolder to
  `readlink -f` of /home/smarton/fasth3/data/t1444/dit_cache's; `text_encoder` left out (converted, deleted after).
  In that cache text_encoder, audio_decoder, vision_tower and two transformer leaves are links into sulphur's cache:
  f202's missing leaves must come from a lane's own conversion (yyz2-c21u08), never from those links.
- No warm JIT of build f1d42f712847 on blx04: the proof job uses its own cold `$Q/jit`.
- Coordinator 06:55 EST: before a blx04 submit read /opt/tt-device-broker/pending-head against installed.sha; wait up
  to 90 s for a match, then submit.
- Next: write the fixture, job1598b4.sh, blx04-submit.sh (template copy), chain1598b4.sh; tp-commit; launch detached
  `ttp detach stoppath1598 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1598/chain1598b4.sh sp1 D,B,C,A`.

## Stop-path proof submitted on blx04 (task 1639, 2026-12-09 07:10 EST)

- Place: blx04's broker, not yyz2-d30u08 (coordinator update 06:33 EST: both lanes had 3-4 FastH3 jobs queued).
- Files (commit 6efc97220208): `drive_flash1598.py` (new autouse `_stop_gate` fixture: a stop that is already there
  skips before the device open), `job1598b4.sh` (tests D, B, A, C in one broker job, budget 550 s, never SIGKILL;
  SIGTERM/SIGUSR1 only when the driver's SigCgt has the bit), `blx04-submit.sh` (template copy), `chain1598b4.sh`.
- Order D,B,A,C: D = stop file there before the start; B = stop right after `T1205 body: the device is open`;
  A = stop 5 s into `converting weights to device` (text encoder, T1588_BUILD=1); C = stop 1 s after the gate line,
  inside the device open. Not covered: a stop inside a render forward.
- Chain: `ttp detach stoppath1598` -> `chain1598b4.sh sp1 D,B,A,C`; state, log and result outside tracked paths:
  `/home/smarton/fasth3/data/t1598/sp1.state`, `sp1.log`, `sp1.result` (JOB line + the STOPTEST/STOPRESULT lines).
  The chain waits up to 100 s for the broker update (pending-head against installed.sha), then submits one job.
- Next: read `sp1.result`; all four `STOPTEST <t>: ok` and `STOPRESULT sp1: clean` -> `ttp note "STOPPATH: ok 6efc97220208"`
  (say E is not covered and the seconds per test against the broker's 10 s); a test `not run` -> one more job
  (`chain1598b4.sh sp2 <tests>`); a miss -> `STOPPATH: miss <what>` with the first error line and the last 20 lines.
- Then: job1598.sh takes the gate's clean skip (`1 skipped` + `T1205 stopped before the device open`) and the SigCgt
  guard; stage our own text_encoder, audio_decoder, vision_tower and VAE leaves to f202 from a lane's own cache
  (blx04's are links into sulphur's cache: never copy those); restage driver and body (`stage1598.sh small`);
  gate1598.sh/submit1598.sh get the conditions: STOPPATH ok, sulphur's task 9912 done, /health with no 'preparing'
  and device_ready + worker_up true, ltx-idle-check rc 0 right before the submit. HOLD stays closed until then.
- `ttp task sulphur status 9912` is not a subcommand: read it with `ttp task sulphur show 9912`.
- Nothing was submitted or changed on f202 or a lane in run 6221.

## sp1 read, driver retry changed, sp2 planned (task 1639, run 6245, 07:30 EST 12-09)
- sp1 = blx04 broker job 464, 07:09:55-07:12:13 EST 12-09, 138 s, exit 0, broker after it: "device healthy; no reset
  needed". Tree ba296b215de6, driver as of commit 6efc97220208. Records: `/home/smarton/fasth3/data/t1598/sp1.result`,
  `b4/jobs/sp1-{A,B,C,D}/flash.log`. Stop to exit, against the broker's 10 s:
  D (stop before the driver starts) ok, gate skip, whole run 7 s; B (stop at `T1205 body`) ok 4.0 s;
  C (1 s after the gate line, inside the device open) ok 9.0 s; A (5 s into the text-encoder conversion) closed the
  device with no SIGKILL but took 13.9 s: over 10 s.
- Why A was slow: the stop file was written at 12:11:43.4 UTC; the main thread's own tick lines read 26/452 tensors at
  12:11:43.405 and 59/452 at 12:11:48.475, so the raises of the first seconds were lost (33 more tensors converted);
  the raise at 12:11:52.99 landed, close line 12:11:53.45. The 8 s stack dump had the main thread in
  `ttnn/operations/core.py:402 from_torch` under `module.py:584 load_torch_tensor`. A CPU-only loop of the host
  part lost 0 of 238 raises (`/home/smarton/fasth3/data/t1598/tmp/swallow.py`, `swallow.log`): the loss is in the
  device conversion call. With the old 3 s retry spacing each lost raise cost 3 s.
- Driver change (this run, uncommitted until the commit that carries this note): retry every 0.5 s (`RETRY_S`), each
  raise's frame kept and logged as `T1205 stop raised N time(s), at: ...`, a second raise before the disarm caught by
  an outer `except KeyboardInterrupt`.
- Known bound: the device open (6.6 s) cannot be interrupted and the close takes 3.2-3.7 s, so a stop that lands in the
  first second of the open ends in about 10-10.9 s. The body's idle pre-check and the driver's gate cover a stop
  before the open. f202 runs no conversion (leaves staged).
- Timing of a full run (twin job 366 `run.log`): transformer leaf 26.5 s, text_encoder 30 s (line
  `loading cache at '<dit>/minimax-h3/text_encoder/...'`), audio_decoder 1.9 s, vae_decoder 4.7 s, `T1205 loaded in
  85.6 s`, first warm clip about 57 s, later clips about 16 s.
- sp2 plan, one blx04 job, budget 550, tests G,L,F,H,A (new letters in `job1598b4.sh`): G stop at the gate line (worst
  case of the open), L 3 s into the cached text-encoder load, F 25 s and H 45 s after `T1205 loaded in` (in the warm
  clip), A the conversion again with the new retry. G,L,F,H run with the text_encoder leaf linked and without
  `T1588_BUILD=1`; A removes that folder and sets it.
- Condition (2a): `ttp task sulphur show 9912` read "status: done" at 07:16 EST 12-09. (2b) /health not yet read.
- Next: extend `job1598b4.sh` (G,L,F,H), killscan, device-lint, tp-commit, launch `chain1598b4.sh sp2 G,L,F,H,A`
  detached; meanwhile `job1598.sh` (clean gate skip accepted, SigCgt guard), /health read, leaves staged from
  yyz2-c21u08's own cache; then the `STOPPATH:` note with seconds per test, gate/submit conditions, proof clip.

## sp2 launched, f202 body fixed (task 1639, run 6245, 07:35 EST 12-09)

- Chain `sp2` runs detached (`ttp detach sp2`, files `tt-project/state/runs/6245/sp2.log|rc`): `chain1598b4.sh sp2 G,L,A,F,H`
  on blx04's broker, one preemptable job of at most 600 s. It waits while task 1642's job runs there
  (blx04-submit.sh refuses a second FastH3 job; the chain retries every 120 s, 40 tries).
  Result: `/home/smarton/fasth3/data/t1598/sp2.result` (`JOB <id> ...` plus the `STOPTEST`/`STOPRESULT` lines),
  per test `b4/jobs/sp2-<t>/flash.log`.
  Tests: G stop at the gate line as the device open starts; L 3 s into the load of the converted text encoder;
  A 5 s into the text-encoder conversion (the only test that converts); F 25 s and H 45 s after the load (warm clip).
- Commits: driver retry 0.5 s and raise frames 8382d9212763; proof body ecd815daadbf; chain cbe41f4c93ba.
- `job1598.sh` (f202 body) changed in this section's commit: SIGTERM and SIGUSR1 go to the driver only when its
  SigCgt shows it catches them (0x4000, 0x200); the loop naps 0.25 s under `wait`, so the broker's SIGTERM is
  seen at once (was up to 1 s, and up to 20 s inside an idle check); the gate's clean skip (rc 0, `1 skipped`,
  `T1205 stopped before the device open`) counts as a clean stop, exit 0, instead of FAILED.
- Next: read sp2.result -> `ttp note "STOPPATH: ok <driver commit> ..."` with seconds per test, or `STOPPATH: miss <what>`.
  Then f202: /health for 'preparing' (condition 2b), leaves staged from yyz2-c21u08's own cache (text_encoder 47 G;
  never blx04's symlinked leaves), `stage1598.sh small`, gate/submit conditions, proof clip, READY, one note to sulphur.

## Leaves copy started, condition reads (task 1639, run 6245, 07:45 EST 12-09)

- sp2: blx04 broker job 469 submitted 07:38:16 EST (the chain waited behind t1642's job). Read
  `/home/smarton/fasth3/data/t1598/sp2.result` when `ttp detach --check tt-project/state/runs/6245/sp2.rc` says ended.
- Condition 2a: `ttp task sulphur show 9912` read `status: done` at about 07:16 EST.
- Condition 2b, NOT met at 07:34:43 EST: f202 `http://127.0.0.1:19090/health` read device_ready True, worker_up False,
  preparing "the users' last model is owed a reload", jobs_running 0, queue_depth 0; ltx-idle-check rc 1 with the same
  words (it now goes busy on `preparing` itself); broker job 539 of ltx-host was the worker loading.
- f202's broker has `TTDEV_GUEST_IDLE_CMD=<ltx-idle-check>` (ledger entry 8508): the broker itself holds guests back
  while the worker is not idle.
- The f202 lane had only the Flash transformer leaf. A job without `T1588_BUILD=1` refuses a missing leaf (it does not
  convert), so the five others are copied: `tt-project/t1598/leaves1598.sh all`, detached as `leaves1598`
  (`tt-project/state/runs/6245/leaves1598.log|.rc`), from the yyz2-c21u08 lane's own cache
  (`/mnt/raid/smarton/fasth3-c21u08/cache/dit/minimax-h3`), relayed through blx04 (the boxes have no route to each
  other), 100 MB/s cap, sha256 list checked before the rename. About 54 G; the lane folder was 42 G of its 300 G cap.
  Ledger entry 8614 (f202). A rerun goes on from the files that are whole; `leaves1598.sh list` reads what is placed.
- Still to do: `chain1598.sh` defaults to `build.env` (5th argument): the proof clip must run with NO build file.
  gate1598.sh: add the /health read (device_ready and worker_up true, `preparing` empty; model: t1599/submit1599.sh
  lines 80-110). submit1598.sh: refuse without a `STOPPATH: ok` record and without sulphur task 9912 done. Then
  `ttp lock f202 -- tt-project/t1598/stage1598.sh small`, a dry test of job1598.sh's new stop loop with stubs, HOLD
  opened only with conditions 1 and 2 met, the proof clip (`chain1598.sh 1 5 flashon-f202 <plan> ""`), READY, one note.

## Route finding: the leaves copy is the long pole (task 1639, run 6245, 07:50 EST 12-09)

- The leaves copy (`leaves1598.sh all`, detached as `leaves1598` in run 6245, c21u08 -> blx04 -> f202) moves about
  1 MB a second: vae_encoder (237 M) took 07:40:34 to 07:44:05 EST. All three ssh routes from blx04 are tunnel ports on
  127.0.0.1 (f202 2224, yyz2-c21u08 2244, f201 2223). The 54 G still missing would take 8 to 15 hours at that rate.
- TYO2 lanes that hold all six leaves as own folders (no links): f201 `/home/smarton/fasth3-f201/cache/dit/minimax-h3`
  and om-f3-gbh02 `/mnt/sulphur/fasth3/cache/dit/minimax-h3`. f201 has no working ssh to om-f2-gbh02 (host key check
  fails, no login of ours between the boxes); a direct copy there needs a route someone must set up. Not done silently.
- Sulphur's answer lets us link to its weights on f202; nothing says the same for its converted cache. Not assumed.
- Changed, not yet staged to f202 (`ttp lock f202 -- tt-project/t1598/stage1598.sh small`): gate1598.sh reads
  /health (device_ready, worker_up true, no `preparing`) after the idle check; submit1598.sh refuses without
  `STOPPATH: ok <commit>` in `t1598/STOPPATH` and without sulphur's task 9912 reading done; chain1598.sh passes no
  build file by default (a job on f202 never converts).
- sp2 = blx04 broker job 469, submitted 07:38:16 EST. Read `/home/smarton/fasth3/data/t1598/sp2.result`; if every test
  is ok and the job ended 0 with "device healthy": `ttp note "STOPPATH: ok 8382d9212763 ..."` and write
  `t1598/STOPPATH` with that line.
- Next: read sp2; rework the copy into short lock batches or a faster route; stage small; proof clip only with
  STOPPATH ok, task 9912 done, /health ok, all six leaves on f202, HOLD opened, fresh tags.

## Stop path proven; leaves go over the TYO2 site network (task 1639, run 6245, 07:55 EST 12-09)

- Condition 1 is met: `STOPPATH: ok ecd815daadbf` (file STOPPATH, commit 91a0d72987b4; note sent). blx04 broker jobs
  464 (older driver) and 469 (driver 8382d9212763, body job1598b4.sh): stops at the gate, as the device open starts
  (10.2 s, the one stop over the broker's 10 s: the open takes about 6.6 s and cannot be interrupted, the close 3.2-3.7 s),
  in the text-encoder load (3.9 s), in the conversion (6.6 s), after the open (4.7 s) and in a warm clip (4.7 s). Each
  time: stopped line, close line, rc 0, no chip holder of ours left, broker says healthy with no reset.
- Condition 2a: sulphur's task 9912 read done (07:16 and 07:48 EST). Condition 2b: f202 /health at 07:34:43 EST still
  showed `preparing` and worker_up false, idle check rc 1: not met at that read. Condition 3 is read by gate1598.sh
  right before a submit.
- Coordinator rule of 07:47 EST for blx04 submits: read field 2 of /opt/tt-device-broker/pending-head and
  /opt/tt-device-broker/installed.sha before each submit; if they differ, queue nothing while a job runs or waits,
  then wait for the match (at most 3 min of idle); never queue behind a running FastH3 job. chain1598b4.sh's pre-submit
  block (90 s, then submits anyway) does not meet it: fix it before any other blx04 submit.
- Leaves: the relay c21u08 -> blx04 -> f202 gave about 1.1 MB a second (all three ssh routes are tunnel ports), so
  the relay job leaves1598 was stopped at 07:52 EST after vae_encoder (placed, sha256 list d7ad2246759b0a44); a part of
  audio_decoder sits in $T/tmp/leaves and a rerun goes on from whole files. Sulphur's terms forbid copying or linking
  its converted caches. Direct route: f201 (om-f2-gbh01.maas 172.16.104.122) and f202 (om-f2-gbh02.maas
  172.16.104.123) share a 100 Gbit network (ens5f0np0); a test listener on f201 172.16.104.122:47598 was reached
  from f202. f201's FastH3 lane has all six leaves as its own folders: /home/smarton/fasth3-f201/cache/dit/minimax-h3.
  No ssh trust f201 -> f202 (and none is made): f201 serves a tar stream on one connection, f202 connects out.
- Next: leaves1598lan.sh (f201 serves, f202 pulls, capped rate, sha256 list check, rename into the cache), then
  `ttp lock f202 -- tt-project/t1598/stage1598.sh small` (gate1598.sh, job1598.sh and the driver changed since the
  last stage), a dry test of job1598.sh's loop, then the conditions, HOLD, the proof clip, READY, one note to sulphur.

## Leaves copy yields at f202's lock; conditions read; hand-off (task 1639, run 6245, 08:08 EST 12-09)

State at 08:08 EST: no device job has been sent to f202, HOLD is closed, gate/job body/driver are not yet restaged.

- Conditions: (1) `STOPPATH: ok ecd815daadbf`, read 07:50 EST. (2a) `ttp task sulphur show 9912` reads done (07:16,
  07:48, 08:00 EST). (2b) f202 /health: 07:34:43 EST not met (worker_up false, preparing); 07:59:40 EST met (idle
  check rc 0; device_ready and worker_up true, preparing none, no job, queue 0). (3) is read by gate1598.sh right
  before a submit. All of them are read again, fresh, before HOLD opens.
- Leaves on f202 (own plain files, each with its sha256 list equal to the source's): transformer (was there),
  vae_encoder d7ad2246759b0a44, audio_decoder afbcee8a1a77676d, vision_tower and vae_decoder (placed 08:00-08:01 EST,
  sums in `$T/LEAVES`). text_encoder (453 files, 46.9 G): 218 files in `$T/tmp/leaves/text_encoder` at 08:06 EST,
  the rest being copied by detached job `leaves1598lan2` (log and rc in state/runs/6245/).
- Route: f201 lane cache to f202 over the TYO2 site network (leaves1598lan.sh), 100 MB/s cap, nice 19, idle io,
  batches of 6 G under a shared `ttp lock f202` released between batches. Coordinator order of 08:02 EST: the copy
  must never keep another project waiting for the box's lock. Since 08:06 EST the script reads
  `ttp lock --probe --json f202` before each batch, every 15 s inside one and around the sha256 pass; when anybody
  waits it stops the batch by a stop file (`$T/tmp/leaves/STOP`), releases the lock and comes back only after two
  reads a minute apart show the lock free with nobody waiting (gives up after 90 min of waiting, exit 75; a rerun
  of `all` goes on from whole files). Correction (08:12 EST): the stops of 08:06:30, 08:07:29 and 08:09:33 EST were no waiters. `ttp lock --probe`
  exits 75 while the lock is held, our own shared hold included, and with pipefail my check then printed a second
  line, which read as a waiter. Every probe of that time shows 0 waiting (08:03:49, 08:05, 08:10 EST, inside and
  outside a hold). Cost: about 6 min of copy time; nobody was kept waiting. Fixed (the probe's exit code no longer
  reaches the check) and tested: inside a hold others=0, outside others=0 and quiet=yes. The running job's next
  batch starts a fresh shell on the fixed file.
- Ledger: f202 #8614 (leaves), #8639 (pull helper); f201 #8638 (listener helper, two small files): after the copy
  run `ssh f201 rm -rf /home/smarton/fasth3-f201/tmp/t1598` and `ttp machines change close 8638`.
- Dry run of job1598.sh's stop loop with stand-ins, CPU only (dry1598.sh): A users arrive: YIELDED, driver out 0.2 s
  after the stop file; B broker SIGTERM, driver deaf to the stop file: SIGTERM at 4 s, TERMED, out at 4.3 s;
  C driver ends by itself: DONE; D driver ignores SIGTERM: no SIGTERM sent, SIGUSR1 at 8 s, no SIGKILL, body waits.
- Note to sulphur 47c29109877ac9a8 (07:58 EST, on the coordinator's order): the stop-path bound (a stop in the first
  0.3 s of the device open takes 10.2 s, over the broker's 10 s; covered by the idle check right before the driver
  start, the driver's gate before the open and f202's broker holding guests back while the worker is not idle) and
  the ask whether f302 is free for task 1599's one preemptable job of at most 600 s. The lane-ready note is still
  to send, once, after READY.

Next steps, in order:
1. `tail -n 3 state/runs/6245/leaves1598lan2.log`: `LEAVES_END rc 0` and six leaves (`leaves1598lan.sh list`). rc 75
   or 1: read `ttp lock --probe f202`, rerun `all` detached when nobody waits. Then close ledger #8638 (above).
2. Read first: `ttp occupancy f202 --step test`, `ttp machines change list f202`, `ttp lock --probe f202` (nobody
   waiting). Then `ttp lock f202 -- tt-project/t1598/stage1598.sh small` (gate1598.sh, job1598.sh, box1598.sh, driver).
3. `tt-project/t1598/submit1598.sh check` (HOLD still closed says BUSY hold; read the gate with `status`).
4. All three conditions fresh and met: open HOLD (line 1 an epoch in the past, tp-commit), launch
   `ttp detach --idle-ok "waits on the f202 broker and its idle window" --step none chain1598 -- tt-project/t1598/chain1598.sh <a> <b>`
   with tags not yet used, no build file; write the `FIRST:` note (time and the three reads) when the job starts.
5. Proof clip against blx04 job 366: latent 9e4ba95f7a2ecf18, frames 0b9816e082610250, audio b0a8bb3af139fae6.
   Equal: READY, then the one lane-ready note to sulphur, ending `[Authored by AI]`.
6. Before any further blx04 submit: chain1598b4.sh must follow the 07:47 EST rule (pending-head field 2 against
   installed.sha; never queue behind a running FastH3 job); today it waits only 90 s.

## Proof job sent to f202 (task 1639, run 6267, 08:25 EST 12-09)

- Leaves: `LEAVES_END rc 0` at 08:18:56 EST, six leaves on f202 (text_encoder sha256 list 04a01f50379f9fcf). f201 helper
  folder removed, ledger #8638 closed. Lane folder 96 G of 300 G.
- Restaged 08:20 EST (`ttp lock f202 -- stage1598.sh small`): driver 29b9e26977ce5f12 (the proven one), job1598.sh
  468ddc3bbc8d2657, gate1598.sh c0041d8dd8a64b03, box1598.sh 5d29f7f2fa7d0639: equal on the box.
- Conditions at 08:21:16 EST (chain's `check`): (1) STOPPATH ok ecd815daadbf; (2) sulphur task 9912 done, f202 /health ok
  (device_ready and worker_up true, nothing preparing); (3) idle check rc 0, only the serving worker (job 543) in the
  broker, nothing queued. HOLD opened (commits 1510aa8e75b7, 696a7e450ba8).
- Chain: detached `chain1598` (run 6267: state/runs/6267/chain1598.log and .rc), tags p2..p5, no build file.
  Job 544 (tag p2, preemptable, 590 s) started 08:21:30 EST. `FIRST:` note written.
- sulphur's f302 answer (its reply 1c4ee809ab2e3bf6): booked until about 10:30 EST, then one preemptable job; task 1599
  has it. No further ask from this task.

Next: chain rc 0 and `rows: ... BYTES_EQUAL` in its log -> `collect1598.sh ready` (READY on the box), add the f202 line
to harness/bin/fasth3-lanes.txt, the one lane-ready note to sulphur (job ids, times, box given back), hand-off.
STOPPED/YIELDED/TERMED: the chain sends the next tag in the next idle window by itself. rc 7/5/6: read
`submit1598.sh status` and jobs/<tag>/RESULT on the box; quote the last 20 log lines before naming a cause.

Status 08:25 EST 12-09 (run 6267): job 544 (tag p2) loaded its modules in 102.8 s (done 08:23:24 EST, 423 s of the
budget left) and started the clip; the box's idle signal still read idle at that time. The run handed off `waiting` on
`tt-project/state/runs/6267/chain1598.rc` (`ttp detach --check <that file>`). The chain's log is
`tt-project/state/runs/6267/chain1598.log`; the steps after it are in the section above. The f202 line for
`harness/bin/fasth3-lanes.txt` is not added yet (only after READY): `f202 f202 /srv/ltx/smarton/fasth3-f202`, with a
comment like f302's that names `tt-project/t1598/submit1598.sh submit <tag> <budget> <label> [<plan>]` as the only way in.

## READY (task 1639, run 6270, 08:32 EST 12-09): the lane is done

- Chain `chain1598` ended rc 0 at 08:29:28 EST. Job 544 (tag p2, f202's broker, preemptable, limit 590 s): 08:21:30 to
  08:28:46 EST, 436.0 s, exit 0, RESULT DONE (both clips), device closed by the driver. No user job or stream came while
  it ran. sulphur's worker was back as job 545 at about 08:29 EST and was loading its model (idle signal rc 1) at 08:30 EST.
- Proof clip (Flash 10 s 1344x768 first + last, hedgehog ex4, seed 44, 6 forwards, tree ba296b215de6) against blx04 job
  366: BYTES_EQUAL: noise, latent 9e4ba95f7a2ecf18, frames 0b9816e082610250, audio. `/home/smarton/fasth3/data/t1598/CMP.txt`.
  f202 warm seconds: encoder 0.39, start-picture encode 0.16, denoise 13.32 (6 x 2.209 + 0.07 set-up), audio 0.06,
  VAE decode 1.27, call 15.261 (residue 0.06), 1-minute load 10.9. blx04 job 366: call 17.186 at load 44.8.
- READY written 08:30 EST: `/srv/ltx/smarton/fasth3-f202/READY` (sha256 8277ef6436300a5d; copy
  `/home/smarton/fasth3/data/t1598/READY`). HOLD stays open (line 1 in the past); close it when sulphur asks.
- Lane line `f202 f202 /srv/ltx/smarton/fasth3-f202` in harness `bin/fasth3-lanes.txt` (harness commits dbd3a7e1,
  80cecd6a; `test_lanes_file` passes). The only way in: `tt-project/t1598/submit1598.sh submit <tag> <budget> ...`.
- The one lane-ready note to sulphur: f6dd178d625d3ff9 (08:32 EST, read by its daemon; job id, times, box given back, no reply needed).
  Text: `/home/smarton/fasth3/data/t1598/note-sulphur-ready.txt`. No further note from this task.
- Clean-up: copy helper `bin/lanpull1598.py` removed from the lane folder, ledger #8639 closed. Open ledger entries of
  ours on f202: #8524 (lane folder), #8614 (leaves); both are the lane itself. Tags used on f202: p1, p2.
- Left for a follow-up (not done here): the job bodies and drivers of t1588, t1593 and t1594 (Beanfield lanes) still
  have the old stop handling (`trap 'true' TERM HUP INT`, driver handlers set inside the test); they have not taken
  the proven loop and driver stop path of commit ecd815daadbf / driver 8382d9212763. t1599 has it (41935a9d7f3b).
