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
