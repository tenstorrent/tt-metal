# Task 1799: checks spill to the Beanfield boxes tagged cpu-beside-device

State at 15:42 PST 12-13 (run 7089).

Done
- Step 1: the owner's words (14:41 PST 12-13, to every project): "Make sure you're leveraging all available boxes
  effectively across all tt-projects." They match ttproject's note 33d8fb86dd9101e8 in direction; "all five boxes
  for CPU work" and the tag are ttproject's reading.
- Read: bin/fasth3-checks-spill-pre, fasth3-checks-stage, fasth3-checks-seed-mirror, fasth3-checks-wrap,
  fasth3_cpu_only.py, the test file, the lock library's probe.

Design of step 2 (harness repo, bin/fasth3-checks-spill-pre)
- beside(alias): ~/.tt-project/machines.json tags the box cpu-beside-device (switch FASTH3_CHECKS_MACHINES).
- For a tagged box the Quad and tt-buddy free rows are not required. Checks: lent (Quad's row names a loan or a
  serving worker), fasth3_job (`ttp lock --probe --json <lock>`: a FastH3 holder that is not shared, or a FastH3
  ticket in <locks>/<name>/<name>.queue/), staged, mirrored, load (1-minute load under 0.75 x cores, one ssh), live
  (the wrapper's --guard on the box). --box mode: lent, fasth3_job, load.
- An untagged box keeps today's rules.
- bin/fasth3-boxes-cpu-only.txt: add yyz2-d30u08 until=2026-12-20.
- One test of the guard in bin/tests/test_fasth3_checks_spill.py.

Next
1. Write and commit step 2 (three files, by name).
2. Step 3: plan check (lock probe, ledger list, occupancy), stage size on yyz2-c31u02, copy the stage to
   yyz2-d30u08 (tar pipe through blx04, nice 19, ionice idle, detached), cpu-only mark, verify, record, mirror base,
   ledger entry (undo: remove the folder; ends 2026-12-20). yyz2-c21u08 only if /mnt/raid stays at 50 GB free or
   more. yyz2-d26u08: nothing (message id 5096's rule, strict reading).
3. Step 4: one `ttp checks` run that spills to yyz2-d30u08 and passes; propose checks.test_run_max.
4. Step 5: `ttp note --reply 33d8fb86dd9101e8 ...`.
5. result.json in the run folder, with no_push.

## State at 15:48 PST 12-13 (after the 4th compaction)
- Step 1 done: the owner's words of 14:41 PST ("Make sure you're leveraging all available boxes effectively across all
  tt-projects.") match the note in direction; "all five boxes for CPU work" and the tag are ttproject's reading.
- Step 2 done: harness commit a28f2114 (pre-hook: tagged + on our CPU-only list -> no free row needed; refuses while a
  FastH3 device job holds or waits on the box's lock, at load >= 0.75 x cores, on a lent row; yyz2-d30u08 on the list;
  test in bin/tests/test_fasth3_checks_spill.py, 16 passed).
- Step 3 plan checks (read-only, 15:44-15:47 PST): d30u08 lock free, no waiters; occupancy "free - may run"; ledger has
  only Quad's entries; no /mnt/raid/smarton/fasth3-checks there yet; 20 T free. Stage on c31u02 is 3.8 GB.
  c21u08: /mnt/raid 59 GB free at 15:47 PST (59 - 3.8 = 55.2 >= 50: the spec's condition allows a stage there).
  d26u08: nothing (message id 5096's rule, strict reading; not on our list; the hook refuses it).
- Next: tar pipe c31u02 -> blx04 -> d30u08 (nice 19, ionice idle, no cpu-only mark copied), detached with ttp detach;
  then the mark, STAGE.txt, verify (IMPORT_OK), `fasth3-checks-spill-pre --record`, `fasth3-checks-seed-mirror`,
  ledger entry (undo rm -rf the folder, expires 2026-12-20); then step 4 (a spilled `ttp checks`), step 5 (the reply
  note to 33d8fb86dd9101e8), result.json in state/runs/7089.

## State at 15:58 PST 12-13 (run 7089, after the 5th compaction)
- Steps 1-2 done: harness commit a28f2114 (pre-hook, list, test; 16 passed).
- Step 3: driver `tt-project/t1799/copy-stage.sh <alias>` (+ `throttle.py`): packs the stage on yyz2-c31u02 once, sends it
  through blx04 in 64 MB slices (each behind `fasth3-checks-spill-pre --box` and under `ttp lock --cpu`), unpacks at nice 19
  and idle io, records, runs `fasth3-checks-stage <alias> --checks` (verify), links the mirror under
  /mnt/raid/smarton/fasth3-checks/mirror and seeds it. It adds the ledger entries itself (the box; yyz2-c31u02 for the
  packed copy) and keeps them in `tt-project/state/fasth3-checks-stage/<key>.t1799-ledger` and `t1799-pack-ledger`.
  Done marker: `tt-project/state/fasth3-checks-stage/<key>.t1799-done`. Rerun = resume. Exit 75 = the box stayed busy.
- Started detached from run 7089 as t1799-stage-d30u08 and t1799-stage-c21u08 (logs and .rc in state/runs/7089/).
  yyz2-d30u08's lock was held by FastH3 task #1783's device job since 15:47 PST: its driver waits in the guard.
  yyz2-c21u08 had 59 GB free on /mnt/raid at 15:50 PST (the driver wants 56 or more before it writes).
- Next: when a driver printed `COPY_STAGE_OK`, step 4: `ttp checks --host yyz2-d30u08 -- <a small pytest target>` only
  while `bin/fasth3-checks-spill-pre yyz2-d30u08` exits 0; then the reply note to 33d8fb86dd9101e8 (step 5), close the
  yyz2-c31u02 pack ledger entry once `t1799-pack-removed` exists, `tp-commit --check`, result.json.
- yyz2-d26u08: nothing (message id 5096's rule, strict reading). yyz2-d35u02: not tagged, out of scope.

## State at 16:15 PST 12-13 (run 7089, before its hand-off)

- Harness commits: a28f2114 (tagged-box path, the FastH3 device-job guard, yyz2-d30u08 on the list) and 5c45b293
  (`fasth3-checks-spill-pre --off <alias> "<why>"` / `--on <alias>`: one step each; file `<key>.off` beside the
  stage records). 17 tests pass in bin/tests/test_fasth3_checks_spill.py.
- Notes sent: reply to Quad 000dedd750f05940; `SENT quad windows`; `WINDOW c31u02: off: ... | on: ...`.
- Route change: copy-stage.sh (1.5 GB from yyz2-c31u02 through blx04) ran at about 200 KiB/s with two dropped
  connections, so it was stopped (`ttp detach --stop`), the packed copy on yyz2-c31u02 removed and its ledger
  entry #10074 closed, the partial file on yyz2-c21u08 removed. Nothing was written on yyz2-d30u08.
- Now running, detached from run 7089: `seed-stage.sh <alias>` (bin/fasth3-checks-stage itself, then the mirror):
  `t1799-seed-c21u08` (ledger entry #10075 stands: same folder; its undo also names the old partial file) and
  `t1799-seed-d30u08` (PROVE=1; it makes its own ledger entry before its first write; it waited behind FastH3
  task 1783's device job). Logs: state/runs/7089/t1799-seed-{c21u08,d30u08}.log, per-box
  state/fasth3-checks-stage/<key>.t1799-stage.log and d30u08.t1799-prove.log.
- Next step, exactly: read the two logs' last lines. `SEED_STAGE_OK <alias>` = staged and mirrored. For
  yyz2-d30u08 read the `PROVE rc` line; if it is not 0, run from a worktree at origin/ltx-rt
  (tt-project/worktrees/t1799-prove): `ttp checks --target origin/ltx-rt --host yyz2-d30u08 --no-device --
  pytest -q models/tt_dit/tests/unit/test_h3_clip_measures.py`, then `git worktree remove` that folder.
  Then step 5: `ttp note --reply 33d8fb86dd9101e8 '<per box>'` (under 1000 characters, [Authored by AI]), and
  the hand-off with the proposed `checks.test_run_max` (3 when all three hosts are staged, one run a host).
- yyz2-d26u08: nothing done (message id 5096's rule, strict reading); yyz2-d35u02: not tagged, out of scope.

## State at 17:40 PST 12-13 (run 7117)

- Both boxes staged: yyz2-d30u08 3.9 GB (17:25 PST), yyz2-c21u08 4.0 GB (17:23 PST, 63 GB free).
- Mirror base was under `mirror/`; ttp accepts only `.../check-mirrors/<key>.git`. Renamed on both boxes at
  17:27 PST (same folder /mnt/raid/smarton/fasth3-checks, so the undo of ledger entries 10079 and 10075 still
  covers it); seed-stage.sh fixed. Before that, run 7114's checks (task 1803) lost two tries to it (exit 75,
  about 14 s each), then passed on yyz2-c21u08 at 17:29 PST (state/runs/7114/checks.log: ltx-unit 42.7 s,
  ltx-ref 38.4 s, h3-host 36.2 s, exit 0).
- `ttp checks --host <spill host>` is the wrong way to prove: it sends push-branch-code-only.sh (a path of the
  project host) to the box, exit 127. A natural spill keeps that check here. To aim one run of ours at one box:
  `TTP_CHECKS_NO_SPILL="yyz2-c31u02:busy,yyz2-c21u08:busy" ttp checks --target origin/ltx-rt --no-device --fresh
  --detach -- pytest -q models/tt_dit/tests/unit/test_h3_clip_measures.py` from tt-project/worktrees/t1799-prove,
  only after `harness/bin/fasth3-checks-spill-pre yyz2-d30u08` exits 0. Started 17:38:57 PST in run 7117.
- bin/fasth3-checks-stage asks the guard before every step now (harness commit 5e78d9c2, with a test): the
  16:06-17:04 PST stage try had asked once and ran on beside task 1802's device job; the 17:23:50-17:25:34 PST
  stage began in a gap between two device jobs of task 1803.
- Coordinator's order of 17:38 PST: no change to the spill set-up before the landing push (about 19:00 PST) is
  out; a set-up failure of a spilled run: `fasth3-checks-spill-pre --off <alias> '<why>'` at once and a note;
  prove runs on yyz2-d30u08 end by 19:10 PST (Quad's 12 h run from about 19:30 PST; the coordinator takes the box
  off the spill at about 19:20 PST and puts it back).
- Left: read the prove run; LOAD d30u08 note; reply to 33d8fb86dd9101e8; remove the prove worktree; result.json
  (checks.test_run_max 3 proposed).
- Prove of 17:38:57 PST did not reach yyz2-d30u08: ttp skipped it for 300 s (BUSY_COOL_S) after its on-box
  wrapper declined another run at about 17:36 PST (a device job held the device), and with the other two hosts
  kept off the run fell back to the project host; stopped by its pid 3942202 after about 26 s (checks.rc 143),
  nothing left. Before the next try: the guard exits 0 and the cool-off is over; read checks.out at once and
  stop the run by its pid if it says "waiting here". `--spill-free` ignores TTP_CHECKS_NO_SPILL.

## Prove done, 17:48 PST 12-13 (run 7117)
- 17:42:44 PST run (head 45a6056d414e, with my extra `pytest -q .../test_h3_clip_measures.py`): spilled to
  yyz2-d30u08; the three push suites passed there (30.1 / 22.9 / 28.6 s, exit 0); my extra command exited 4
  (a bare `pytest` on a spill host runs with the checks env's python, which has no numpy: conftest import).
  ttp called it a spill-env fault and ran the checks again on the project host: stopped by its pid 4100226
  (checks.rc 143). Not a set-up fault of the box, so no `--off`. One record in state/checks-spill-fails.json
  (my head, sig import:numpy); it is per head and check set and holds no other run.
- 17:46:20-17:47:57 PST run (head 13e7d49f9579 = origin/ltx-rt, push checks only): spilled to yyz2-d30u08,
  "4 check(s) passed on 13e7d49f9579": ltx-unit 30.1 s, ltx-ref 24.0 s, h3-host 29.5 s there, the path check here.
  Guard exit 0, lock free and load 4.3 of 64 before the start. Log: state/runs/7117/checks.log.
- Prove worktree removed. Left: reply to 33d8fb86dd9101e8, result.json (checks.test_run_max 3 proposed).
