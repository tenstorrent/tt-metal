# t1597: FastH3 device lane on f201 (TYO2, om-f2-gbh01)

Order: message ids 4379 and 4386 (order key o634). Lane folder on f201: `/home/smarton/fasth3-f201` (ledger change #8483,
ends 2026-12-23 01:14 EST; its undo is in the ledger entry). Touch only that folder there.

## Done (run 6035, 2026-12-09)
- 01:08 EST: f201 is on `machines.allowed`. Notes sent: Quad 933288ef24b29c0b, sulphur 77fbef8301b8df52 (answers: none yet).
- 01:13 EST: coordinator update acked: f201 is shared with serving (message id 4386); set up beside Quad's run and sulphur's
  set-up at nice 19; device jobs only through the box's broker under the lock shared with Quad. Run 6035's Restrictions
  block names neither 4379 nor 4386, so run 6035 does CPU-side set-up and notes only and opens no device.
- 01:14 EST: lane folder made, ledger #8483.
- Box facts: hostname OM-F2-GBH01, Ubuntu 22.04, Python 3.10.12, 64 CPUs, 566 G RAM, /home/smarton on nvme1n1 (4.8 T free),
  / is 91% full (nothing goes there), uv at /usr/local/bin/uv, no hf, no ccache. tt-device-broker runs with the device
  lock (TTDEV_LOCK=1: only broker jobs open chips; TTDEV_EXPECTED_CHIPS=32). `tt-device-mcp run-bg -w DIR -t S --preemptable`.
- Quad task #15458 holds f201 exclusive since 01:05 EST (post-visit health run): no device opened.

## Design
- T=/home/smarton/fasth3-f201, W=$T/tree-ba296b215de6 (git archive of ltx-rt ba296b215de6), B=$T/build-f1d42f712847
  (rsync of blx04's /home/smarton/fasth3/data/builds/f1d42f712847), venv by uv, Flash + base H3 from Hugging Face with
  no token, adapters and upscaler by rsync from blx04, sha256 against blx04's lists. CPU work nice 19, cores 56-63.
- job1597.sh is a broker job (preemptable, at most 600 s): returns 0 for done and for stopped-on-time, verdict in
  jobs/<tag>/result; chain1597.sh (blx04 side, chainlib) sends leaf-build jobs, then the proof job, then ROWS.txt.

## State at 01:28 EST 12-09 (run 6035)
- Written: box1597.sh (box side: venv, weights from Hugging Face, sha256, import check), stage1597.sh (blx04 side:
  `all` = small files, upscaler, venv, weights in the background, tree, build copy, import check, adapters; 10 markers
  DONE-{small,tree,build,venv,check,flash,base,transformer,adapters,upscaler} in the lane folder), drive_flash1597.py
  (t1594's driver, switch T1597_BUILD=1), job1597.sh (the broker job: verdict in jobs/<tag>/result, exit 0 unless FAILED).
- 01:22 EST: the message id 4386 exception arrived as a new binding restriction; 01:25 EST (turn 6046.1): it is in the
  charter, the proof clip may run through f201's broker under the lock shared with Quad (preemptable, at most 600 s).
  When READY: add f201's line to harness/bin/fasth3-lanes.txt and to the box list in the coordinator rule 'Device submit
  script (FastH3, #1359)', commit both by file name (follow-up 16673; harness test test_lanes_file).
- Still to write: chain1597.sh (chainlib; broker jobs under `ttp lock f201`), probe1597.sh, ready1597.sh.
- Set-up launch: `ttp detach setup1597 --idle-ok "waits on copies to f201 and its downloads" -- tt-project/t1597/stage1597.sh all`
  (log and rc in the run folder of the run that launched it; weights log /home/smarton/fasth3/data/t1597/weights.log).
- Obligation o634: `ttp obligation progress o634 "<evidence>"` every 2 h; receipt once READY is checked.

## State at 01:47 EST 12-09 (run 6035, hand-off `waiting`)
- Set-up `setup1597` started 01:28 EST and ended rc 1 at 01:37:58 EST: the ssh route to f201 (both names go to
  127.0.0.1:2223 on blx04, a loopback forward that is not ours) dropped at 01:37:51 EST. First error line:
  `01:37:51 EST tree: rsync error: error in socket IO (code 10) at io.c(883)`. The route was back by 01:44 EST and
  `uptime -s` on the box read 06:41:47 UTC = 01:41:47 EST: f201 restarted between 01:37 and 01:42 EST. Not by us (we
  hold no sudo there and sent no device job); Quad's health run #15458 held the box at the time. The lane folder kept
  its files.
- On the box so far: DONE-small, DONE-upscaler (sha256 equal), DONE-venv (torch 2.11.0+cpu); Flash fetched (26 G), its
  sha256 check not yet run. Still to do: tree, build copy, import check, Flash sha, base H3, transformer, adapters.
- The copy to f201 runs at about 1 MB/s: the build copy now uses rsync -z; the adapters (4.2 G) are the slow part and
  the proof clip does not need them.
- Other work seen on f201: ttproject task #11432's build since 01:28 EST (load 33-87 around 01:30 EST); sulphur's
  serving set-up. The proof clip needs a 1-minute load of 16 or less, else a retake.
- f201's broker: `tt-device-mcp run-bg -w DIR -t 600 --preemptable '<one quoted command>'`.
- Launched detached in run 6035 (logs and rc files in tt-project/state/runs/6035/):
  - `resetup1597` = resetup1597.sh: waits for the route, then runs `stage1597.sh all` until all 10 markers exist
    (8 tries; the weights step runs under `flock -n $T/tmp/weights.lock`, so two never overlap).
  - `chain1597` = chain1597.sh: waits for the 8 markers a job needs, reads the chip count under `ttp lock f201`
    (sysfs only; under 32 twice: no device job, one note to Quad, a `CPU_ONLY` row), then the leaf-build jobs
    (label flashon-f201b, tasks/build.env) and the proof job (label flashon-f201), each a broker job of at most 600 s,
    preemptable, under `ttp occupancy f201 --step test` and `ttp lock f201`; then
    /home/smarton/fasth3/data/t1597/ROWS.txt (records beside the twin, `BYTES_EQUAL` or `BYTES_DIFFER`, LOAD lines,
    PSNR when bytes differ). State file tt-project/t1597/chain1597.state (chainlib); a relaunch adopts its jobs;
    after a fix set T1597_GEN=<letter>. Job logs: /home/smarton/fasth3/data/t1597/chain/.

## State at 02:05 EST 12-09 (run 6061, hand-off `waiting`)
- Quad answered 933288ef24b29c0b with note b82505a08e7b8d57: its full tray-test run on f201 ends about 02:45 EST (03:30 EST
  at the latest); CPU-only set-up at nice 19 is fine meanwhile; device jobs take the lock f201 as its own do, so the proof
  clip runs after its run and only while f201 is not serving (on a pass sulphur puts the box into service at once; users
  first). Leave alone its folders (quad-traytest*, quad-triage, quad-fleet*), its run dirs and results, the serving tree,
  units and boot settings. No reset, cycle, chip write, TDP or clock change. A chip count under 32 goes to Quad as a note.
- The restart of 01:37:51 EST was the box's broker's own recovery (its log: "idle escalation: 24/32 chip(s) off the bus"),
  not ours. Its start check after it read 32 chips.
- sulphur has not answered 77fbef8301b8df52.
- Markers on the box at 02:04 EST: small, tree, venv, flash, base, transformer, upscaler (7 of 10). Running: the build
  copy (2.0 of 6.9 G, rsync -z), then the import check and the adapters (`resetup1597`, run 6035, still running).
- New: gate1597.sh (`check`: exit 0 GO / 75 BUSY with the reason). It holds until 02:45 EST (T1597_NOT_BEFORE), while
  another task holds f201 exclusive (`ttp machines activity f201`; the caller's own lock is left out by TTP_TASK_ID),
  while a process of Quad's run shows on the box (`quad-traytest` or `run.sh --mode`), while the broker runs or queues
  anything but the serving worker, and while sulphur's own idle check
  (/home/sulphur/ltx-server/deploy/host/ltx-idle-check, read-only) says in use. With the serving worker in the broker
  it says GO only if tt-project/t1597/ROUTE holds `route=broker`, and that file is written only from sulphur's answer.
  At 02:04 EST it read "BUSY Quad's run shows on the box (4 processes)" with the time floor off.
- chain1597.sh now asks the gate before each new broker job (a job already on record is adopted, not gated). On BUSY it
  sends nothing, reads again every 2 min, writes the reason on change, and ends `CHAIN_HELD` (exit 10) after 4 h of
  BUSY on one job. When the reason is "no route" it sends note-sulphur-route.txt to sulphur once (id kept in
  /home/smarton/fasth3/data/t1597/chain/route-asked). It posts `ttp obligation progress o634` at each change and
  every 90 min. It reads the gate before it asks for the box lock (the chip read and each job), so no lock request
  reaches Quad's run. The old chains (run 6035, and run 6061's first, neither had sent a job) were stopped; the one
  that runs is `chain1597b` of run 6061: rc file tt-project/state/runs/6061/chain1597b.rc, log beside it.
- Also new: submit1597.sh (one gated broker job, for other tasks), ready1597.sh (`show|put`; put needs
  /home/smarton/fasth3/data/t1597/PROOF.txt), wake1597.sh (the retry_when probe: chain ended, or sulphur answered).
- Not built: the `route=yield` path (sulphur's yield_submit.py). Build it only if sulphur picks it.
- 02:07:48 EST: the 8 markers a job needs are on the box (the build copy ended, import check `IMPORT_OK torch 2.11.0+cpu`,
  grids [4, 6, 8]); adapters still copying (`resetup1597`). chain1597b logged "set-up done, waiting with no lock asked
  for: BUSY Quad's tray test has the box until about 02:45 EST". Run 6061 handed off `waiting` on wake1597.sh at 02:10 EST;
  milestone note and `ttp obligation progress o634` sent at 02:08 EST.

## State at 03:05 EST 12-09 (run 6108, hand-off `waiting`)
- Coordinator's updates of 02:45 and 02:52 EST: the proof clip does not wait for sulphur's answer (message id 4386),
  but Quad's hold on f201 is honoured first (Quad's note d46f1bdbf0d3f173: its tray-test full run holds the box from
  02:00 to about 04:30 EST; nothing is queued on f201's broker until Quad posts the result). No clock, no marker file.
- f201 at 03:00 EST: Quad's broker job 447 (`bash /home/ubuntu/traytest-full-44861/job.sh`, PREEMPTABLE 25min, started
  02:19:43 EST) runs, nothing queued; `ttp machines activity f201` shows `holds f201: task #15477 (run 44861), detached
  jobs since 02:14 EST`; 1-minute load 19 on 64 CPUs (task 1609's replay1609, 16 threads at nice 19, machine change
  8504, plus Quad's run). A new broker submit would preempt job 447 (it is past its 25 min): never send one while it shows.
- gate1597.sh rewritten (renamed over; the running chain calls it fresh each read): no clock; BUSY on any `holds f201:`
  line of another task, on a Quad process (traytest, run.sh --mode), on any job of another owner in the broker's
  RUNNING or QUEUED rows, and on the broker's own recovery hold (newest `hold` row of RECENT reads `started`). Each of
  those lines carries "Quad's" or "another task holds", the words chain1597b's first loop waits on with no lock asked.
  Serving side: only the serving worker on the broker (preemptable, past its limit) + idle check rc 0 + sulphur told
  (a note id in data/t1597/chain/route-asked, which the chain's `ask_route` writes when the gate says "no route";
  or `route=broker` in ROUTE) is GO. note-sulphur-route.txt is now the tell-before-the-first-job note (977 chars).
- chain1597b (run 6061) is alive and holds: log line of 03:00:31 EST reads `BUSY another task holds the box: holds
  f201: task #15477 ...`. Nothing of ours is on f201's broker, no f201 lock is held by us.
- wake1597.sh rewritten: passes when the chain is over (`ttp detach --check`, live job record, any exit code), or alive
  but silent 15 min while the gate reads the box free (the chain logs only when the gate text changes). It no longer
  tests for sulphur's answer.
- Notes: reply to Quad's d46f1bdbf0d3f173 queued as c5da07bca37ce41d (does task 1609's CPU replay disturb the tray
  test? FastH3 moves it if so). If Quad says it disturbs: a progress line starting `FIRST:` for the coordinator and a
  note to task 1609. sulphur has not answered 77fbef8301b8df52; nothing waits on it.
- Load: with replay1609 on the box the 1-minute load stays over 16 (64 CPUs there, 32 on blx04). The proof job's
  start line carries the load; judge the seconds with it, and retake (T1597_GEN) after replay1609 ends if the
  forwards read slower than blx04's 2.22 s.

## Next step (the wake)
1. `tt-project/t1597/wake1597.sh` says why the run woke; then `ttp detach --check
   tt-project/state/runs/6061/chain1597b.rc` and the tail of chain1597b.log (run 6061). Read Quad's answer to
   c5da07bca37ce41d and its result note. Chain ended CHAIN_HELD (10): if Quad's hold is still on, relaunch
   `ttp detach chain1597 --idle-ok "waits on Quad's run and the f201 broker" -- tt-project/t1597/chain1597.sh`
   and set R and RC in wake1597.sh to the run folder and rc file that prints. Alive but silent: find where it hangs
   (its own pid only), stop that and relaunch the same way.
2. Chain ended 0: judge /home/smarton/fasth3/data/t1597/ROWS.txt (bytes equal or not; seconds with the stage split;
   forwards beside blx04's 2.22 s; the load at the proof job's start, retake with T1597_GEN if over 16 and slower;
   the reconcile line per-step x steps + stages = whole clip, residue named; the gap line: Flash 10 s first+last
   stands at 15.13 s against 8.0 s, no cut measured here).
3. Write /home/smarton/fasth3/data/t1597/PROOF.txt (the judged rows), then `tt-project/t1597/ready1597.sh put`: READY in
   the lane folder and tt-project/t1597/READY: folder, tree ba296b215de6, build f1d42f712847 (say the commit: update
   of 02:18 EST), what is staged, bytes equal yes or no, host load, the box's state (Quad's tray test and sulphur's
   set-up now; serving later) and how to submit in each: a broker job, preemptable, at most 600 s, under
   `ttp occupancy f201 --step test` and `ttp lock f201` (tt-project/t1597/submit1597.sh); once it serves, only while
   no user job or stream is on it, sulphur told before the first one. First job on the lane: task 1591's HyperFlow
   and LightX2V arms. Until the tip build is there a Flash 15 s first+last job sets
   MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0.
4. `ttp note "READY: f201 <marker path> <bytes equal or not>"`; add `f201 f201 /home/smarton/fasth3-f201` to
   harness/bin/fasth3-lanes.txt and f201 to the box list of the coordinator rule 'Device submit script (FastH3,
   #1359)', commit both by file name in the harness repo (follow-up 16673; test_lanes_file);
   `ttp obligation receipt o634 "<evidence>"`; one note to sulphur with what ran on f201 and when ([Authored by AI]).
5. Then the ltx-rt tip build (update of 02:18 EST): check /home/smarton/fasth3/data/builds/a29b7b89691c is complete
   (`fasth3-build --key b3c81d4fdda5`), copy it and the tree of the tip to f201 at nice 19 the way stage1597.sh does
   (new folders build-a29b7b89691c and tree-<tip>), import check, then update READY with the new commit.
6. Chain ended non-zero: quote the last 20 lines of the failed job's log and its first error line before naming a
   cause. A route that stays down past its grace: one note each to sulphur (recovery owner) and Quad with the evidence.
7. Exit codes of the chain: 3 set-up or markers, 4 a leaf-build job, 5 the proof job, 6 chips under 32 after 5 h,
   10 CHAIN_HELD (the gate said BUSY for 4 h from 02:07 EST: nothing was sent; the reason is in the log's last lines).

## State at 04:05 EST 12-09 (run 6147)

- Quad's tray-test job 447 ended at 03:42 EST: failed, exit -9 after 5013 s, when the broker took a recovery
  hold (chip 19 left the PCIe bus; bridge reset failed; `tt-smi -glx_reset` passed; hold ended 03:47 EST,
  "device RECOVERED ... ready for tenants"). The broker also records a power cycle at 01:37 EST (24 of 32 chips
  off the bus). No result note of Quad reached this task; c5da07bca37ce41d has no answer.
- chain1597b (run 6061) ended rc=4: leaf-build jobs 454, 455, 456 (b1-b3) each ended in 3 s with
  `RESULT REFUSED busy chips held`. Cause: job1597.sh's own `holders()` matched by name sulphur's
  `ltx_server.precache_daemon` (pid 1643, user ltx-host; host-only weight conversions, its docstring: "Nothing here
  touches the device or the broker."). Fix: that name is skipped; installed on f201; `job1597.sh holders` = none.
- Relaunched as chain1597c with `T1597_GEN=c` (pid 490919; log and rc in tt-project/state/runs/6147/chain1597c.*).
  04:00:52 EST chips 32 of 32, load 3.14. Broker job 457 (b1c) submitted 04:01:00 EST and it opened the device:
  at 04:02:36 EST it wrote the transformer cache (convert 63 s). sulphur's ltx-host stays stopped (change 8435).
- wake1597.sh now reads run 6147's chain1597c.rc.
- Next step: unchanged, "Next step (the wake)" above, with chain1597c in place of chain1597b. If a job is refused
  again: read `/home/smarton/fasth3/data/t1597/chain/<tag>.log` and chips.log first.

## Update of 04:03 EST applied (run 6147, 04:07 EST)

- Quad's note f77e18f509bd220f: f201 failed its full tray test, is not going into LTX service, free to share under
  `ttp lock f201` while not serving. READY now needs the proof clip twice, as two jobs, both byte-equal to the twin
  (noise, latent, frames, audio). If they differ: no READY, no rows from the box, progress line
  `FIRST: f201 proof differs: <what>`, and the stage and chips that differ go to Quad with
  `ttp note --reply f77e18f509bd220f "<rows> [Authored by AI]"`.
- chain1597.sh now has a second proof label `flashon-f201r` (tags q1c..) and ROWS.txt says BYTES_EQUAL only when both
  proof records equal the twin. chain1597c runs the older text (leaf builds, first proof); chain1597d.sh (detached,
  run 6147) waits for its rc 0 and runs the chain again, which sends only the second proof job and rewrites ROWS.txt.
  wake1597.sh reads both: wakes when chain1597c failed, when chain1597d ended, or on a hung chain.
- sulphur told the first job started: note queued as number 11 of the outbox, its id will be 66ba497befc94c59.
- tip1597.sh (detached, run 6147, log tip1597.log): copies blx04's build a29b7b89691c (the build key of the ltx-rt tip
  2b2e9aef9905) and tree-2b2e9aef9905 to f201 as new folders, import check, file DONE-tip on the box. CPU only.
  job1597.sh still runs tree-ba296b215de6 on build-f1d42f712847 (the proof's tree); READY names both.
- At the wake: 1. wake1597.sh, the tails of chain1597c.log and chain1597d.log; 2. /home/smarton/fasth3/data/t1597/ROWS.txt
  (three records: both proof labels and the build label); 3. BYTES_EQUAL: PROOF.txt, `ready1597.sh put` (with the tip
  folders when DONE-tip is on the box), `ttp note "READY: f201 ..."`, lanes file line and coordinator rule in the
  harness repo, o634 and o639 receipts, the closing line to sulphur; BYTES_DIFFER: the FIRST line and the reply to Quad.

## State at 04:17 EST 12-09 (run 6157)

- Why run 6147's chains ended rc=4: leaf-build job b1c (broker job 457) loaded cold in 401.6 s (leaves built: transformer,
  text encoder 110.8 s, audio decoder 51.5 s, VAE decoder 67.6 s, vision tower, VAE encoder; JIT cache 0 of 1386 hits), was
  inside a load at its 570 s deadline, stopped cleanly on SIGTERM (test passed, `stopped` written, leaves kept), but
  `timeout` returned 124 and job1597.sh called that FAILED and exited 6. No proof job was sent.
- Fix: job1597.sh reads rc 124 with a `stopped` file and a passed test as STOPPED (exit 0, send it again). Installed on
  f201 (`/home/smarton/fasth3-f201/bin/job1597.sh`, sha256 785983551707c829...).
- The exit 6 made f201's broker run its own post-job gate (not ours): row 458 hold "device unverified: gate/post-job",
  row 459 `tt-smi -glx_reset` (exit 0), row 460 fabric check (exit 0), row 461 "device RECOVERED, hold ended" at
  04:15 EST. Chips 32 of 32 after it. gate1597.sh read the hold as BUSY (row 458), so no job could be sent into it.
- Chain state file moved out of the tracked folder (coordinator, 04:13 and 04:15 EST): it is now
  `/home/smarton/fasth3/data/t1597/chain/chain1597.state` (b1c..b3c of run 6147 are in it); the tracked copy is removed.
- Coordinator update 04:15 EST: Quad's note 0c6b9d4c9b94fa3c (f201 failed tray-test full, a chip dropped in each of two
  runs; Quad runs nothing more there, its runs ended 03:44 EST). Expect a chip to drop in some jobs: a job that fails by a
  chip that does not read is a result: one line to Quad with `ttp note --reply 0c6b9d4c9b94fa3c "<chip address, time>
  [Authored by AI]"`, never a reset, reboot or chip write of ours. READY needs the proof clip byte-equal twice in a row,
  and READY's text must say: rows from f201 count only from jobs whose own first clip matches its twin.
- Running: chain1597e (detached from run 6157 at 04:16 EST, `T1597_GEN=e`): leaf-build jobs b1e.. (label flashon-f201b),
  proof p1e.. (flashon-f201), second proof q1e.. (flashon-f201r), then ROWS.txt. Log and rc:
  `tt-project/state/runs/6157/chain1597e.log`, `.rc`. chain1597d.sh is not used any more.
- wake1597.sh reads run 6157's chain1597e.rc (wakes when it ended, or when it is silent 15 min while the gate says GO).
- tip1597 (run 6147, pid 1007753) still copies the tip tree and build; READY names them only if DONE-tip is on the box.
- At the wake: as in "Update of 04:03 EST applied" above, with chain1597e's log; a FAILED job: read
  `/home/smarton/fasth3/data/t1597/chain/<tag>.log` and the box's `jobs/<tag>/flash.log` first (last 20 lines, first
  error line), and chips.log for a chip that dropped.

## State at 04:25 EST 12-09 (run 6161, hand-off `waiting`)

- chain1597e ended rc=4: its leaf-build job b1e (broker job 462, 04:16:28-04:18:42 EST) FAILED after 109 s.
  First error line (`f201:/home/smarton/fasth3-f201/jobs/b1e/flash.log:675`):
  `TT_THROW: Kernel file models/tt_dit/layers/kernels/aa_snake_reader.cpp doesn't exist in any of the searched paths!`
  Cause, host side, no chip involved: the build copy `build-f1d42f712847` has no `models/`, and the job ran with
  `TT_METAL_HOME=$B` and cwd `$O`, so the tree's own kernel sources were not found. Loads before it were warm (35.4 s).
- Fix: `job1597.sh` exports `TT_METAL_KERNEL_PATH=$W` (the same fix as t1588's job1588.sh). Installed on f201
  (`bin/job1597.sh`, sha256 prefix 83e090098eab930a on both sides).
- New in `job1597.sh`: a tasks/ file line `T1597_BUILD=build-<12 hex>` picks the build folder, so the tip tree
  (`T1597_TREE=tree-2b2e9aef9905`, `T1597_BUILD=build-a29b7b89691c`, `DONE-tip` is on the box) runs on its own build.
- The exit 6 of job 462 made f201's broker run its own post-job check (hold row 463, reset and fabric check of the
  broker's own, not ours); it had ended by 04:22 EST. Chips 32 of 32 at 04:22:32 EST, load 9.03.
- chain1597f (pid 2531114, `T1597_GEN=f`) started 04:22 EST: log `tt-project/state/runs/6161/chain1597f.log`, rc file
  `tt-project/state/runs/6161/chain1597f.rc`. It submitted b1f (broker job 467) at 04:22:43 EST; then p1f (proof) and
  q1f (second proof), then `/home/smarton/fasth3/data/t1597/ROWS.txt`.
- `wake1597.sh` reads run 6161's chain1597f.
- At the wake: the steps of "Update of 04:03 EST applied" above (ROWS.txt, then READY or the FIRST line). A chain
  rc=4 or 5 again: read `f201:/home/smarton/fasth3-f201/jobs/<tag>/flash.log` first error line before anything else;
  a chip that does not read goes to Quad as one line (`ttp note --reply 0c6b9d4c9b94fa3c`), no reset of ours.

## State at 04:45 EST 12-09 (run 6172): READY is out; a check of the tip build runs (chain1597t)

- chain1597f (run 6161) ended rc=0 at 04:30 EST: b1f, p1f, q1f (broker jobs 467, 468, 469) all DONE, each equal to the
  blx04 twin on noise, latent, frames and audio. Judged rows: /home/smarton/fasth3/data/t1597/PROOF.txt (15.74 s a clip,
  6 x 2.287 s forwards, load 2.3-5.7, 32 of 32 chips; reconcile and gap lines in it).
- READY written 04:37 EST: f201:/home/smarton/fasth3-f201/READY, tt-project/t1597/READY (commit e242b2425833),
  /home/smarton/fasth3/data/t1597/READY.txt. `ttp note "READY: f201 ..."` sent. ready1597.sh now says the box's state
  (out of LTX service after Quad's tray test) and names the tip tree and build; a file
  /home/smarton/fasth3/data/t1597/TIP.txt, when present, is the tip's device-check line in READY.
- On the box: tasks/tip.env (T1597_TREE=tree-2b2e9aef9905, T1597_BUILD=build-a29b7b89691c) and tasks/tipbuild.env (the
  same, then T1597_BUILD=1 for the leaf writer).
- Lane line `f201 f201 /home/smarton/fasth3-f201` in harness bin/fasth3-lanes.txt and the coordinator's rule
  'Device submit script' names f201 as READY: harness commit e91b4167 (15 tests of the two harness test files pass).
- Obligations: receipt on o634, progress on o639 (04:45 EST).
- Notes: closing note to sulphur queued as c6a8fd5700a1251a (what ran on f201 and when; replaces 66ba497befc94c59,
  which was still in the outbox). sulphur never answered 77fbef8301b8df52. Quad answered 933288ef24b29c0b with
  b82505a08e7b8d57 and later f77e18f509bd220f and 0c6b9d4c9b94fa3c (the box failed the tray test, free to share).
- Tip check: chain1597.sh takes T1597_BL, T1597_PL, T1597_PL2 (labels), T1597_BENV, T1597_PENV (tasks files) and
  T1597_ROWS. Launched 04:38 EST as
  `ttp detach chain1597t --idle-ok "waits on the f201 broker" -- env T1597_GEN=t T1597_BL=tipon-f201b T1597_PL=tipon-f201
  T1597_PL2=tipon-f201r T1597_BENV=tipbuild.env T1597_PENV=tip.env T1597_ROWS=/home/smarton/fasth3/data/t1597/ROWS-tip.txt
  tt-project/t1597/chain1597.sh`; log and rc in tt-project/state/runs/6172/chain1597t.{log,rc}. First job b1t is broker
  job 470 (04:38 EST, compiling that build's kernels).
- Next step if a wake finds the chain ended: rc 0 and `BYTES_EQUAL` in ROWS-tip.txt: write TIP.txt (one line: the tip
  build ran the proof clip equal to the twin on jobs b*t, p1t, q1t, with seconds and load), `ready1597.sh put`, tp-commit
  READY, one `ttp note`, hand off done. BYTES_DIFFER or a failed job: quote the log's first error line and last 20 lines,
  say in TIP.txt that the tip is not proven on f201 (jobs at the tip stay on the other lanes), put, hand off done with
  a follow-up. A chip that does not read: one line to Quad (`ttp note --reply 0c6b9d4c9b94fa3c`), nothing else.

## State at 04:50 EST 12-09 (run 6172): the tip check and the hand-off scripts

- Tip check: chain1597t (tags b1t, p1t, q1t; rows `/home/smarton/fasth3/data/t1597/ROWS-tip.txt`; log and rc
  `tt-project/state/runs/6172/chain1597t.log` / `.rc`). b1t (f201 broker job 470, compiled the tip build's kernels) ended DONE
  at 04:44 EST, p1t DONE at 04:46 EST, q1t was running when this was written.
- `tt-project/t1597/tipdone1597.sh` (model-free): exit 1 while the chain runs; else writes
  `/home/smarton/fasth3/data/t1597/TIP.txt` (TIP_EQUAL, TIP_DIFFER or TIP_NOT_PROVEN), runs `ready1597.sh put`, commits
  `tt-project/t1597/READY`, sends one `ttp note`. `T1597_TIPDONE_DRY=1` prints the verdict and writes nothing.
- `tt-project/t1597/finish1597.sh` (model-free, the `on_pass_cmd` of a waiting hand-off): runs tipdone1597.sh; on TIP_EQUAL
  it fills `@TIP@` in `/home/smarton/fasth3/data/t1597/final.json` and writes that done hand-off into `$TTP_RESULT`; anything
  else exits 3 with the verdict and the chain log's tail, so a run wakes.
- `/home/smarton/fasth3/data/t1597/handoff.py` (data folder, not tracked) holds the hand-off's text: `handoff.py waiting`
  writes run 6172's result.json (waiting) and final.json; `handoff.py done /home/smarton/fasth3/data/t1597/TIP.txt` writes
  the done one.
- Next step for a woken run: read TIP.txt, ROWS-tip.txt and the chain log. A failed job: quote its first error line and
  its last 20 log lines, say in TIP.txt that the tip is not proven on f201, `ready1597.sh put`, tp-commit READY. A chip that
  does not read: one line to Quad (`ttp note --reply 0c6b9d4c9b94fa3c "<chip address, time> [Authored by AI]"`), no reset.
  Then the done hand-off (`handoff.py done`, the tip sentence corrected by hand where the verdict is not TIP_EQUAL).
