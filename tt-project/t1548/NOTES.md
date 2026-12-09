# Task 1548: FastH3 off the Beanfield boxes their owner asked back

State at 18:40 EST 2026-12-08 (run 5868, handed off `waiting` on `tt-project/t1548/probe.sh`).

## Done
- Step 1 (18:19 EST): rows per box in `rows-yyz2-*-1.txt`, folder inventories in `inv-yyz2-*-dev1452.txt`.
  - yyz2-d26u02: about 445 G (fasth3-checks 4.0G, fasth3-dev1452 197G, fasth3-score 2.8G, fasth3-t1469 77G,
    fasth3-t1536 27G, fasth3-t1542 137G). Processes then: task 1542 pids 625502 625503 660896 660894,
    task 1536 pids 638132 638133 645834 (two CPU reference renders with their guards).
  - yyz2-d35u08: fasth3-dev1452 301G (out 1.2G, jobs 3.1M, tasks, detach, logs are the result files),
    fasth3-score 2.8G; no FastH3 process.
  - yyz2-b20u20: fasth3-dev1452 78G, staging only; no FastH3 process.
- Step 3: harness commit 2db2bbdc (the daemon's "local harness changes before template upgrade" commit of 18:33 EST
  took my six files): `bin/fasth3-boxes-withdrawn.txt` (the ten aliases, the reason, message id 4245),
  `bin/fasth3_withdrawn.py`, checks in `bin/fasth3-score-bean` and `bin/fasth3-checks-spill-pre`, one new test case in
  each of `bin/tests/test_fasth3_score_bean.py` and `bin/tests/test_fasth3_checks_spill.py` (19 passed, twice).
  Real tools: `fasth3-checks-spill-pre yyz2-d26u02` exits 75 with "the owner asked the box back";
  `fasth3-score-bean up` has host yyz2-d30u08 and a hosts record of yyz2-d30u08 and yyz2-c31u02 only.

## Blocked
- Step 2: since about 18:21 EST the outage guard refuses every ssh to the three boxes (sulphur's record, no covers
  value). The coordinator's update of 18:26 EST: no ssh try, go around nothing, wait on a read-only read of
  `ttp machines outage yyz2-d26u02` (a covers value or no entry). It asked sulphur (note f1df06845f9b8f9a).

## Next step once ssh passes (the update of 18:26 EST: this task owns every action on the three boxes)
1. yyz2-d26u02: read the command line of the seven pids, TERM those still FastH3's by literal pid, KILL after 20 s
   if one stays, list again, `ttp note "t1548: yyz2-d26u02 has no FastH3 process, <time>"`.
2. Copy off to blx04 what is not there: yyz2-d35u08 `fasth3-dev1452/{out,jobs,tasks,detach}` and top-level logs to
   `/home/smarton/fasth3/data/t1548-kept/yyz2-d35u08/` (run `df` first); on yyz2-d26u02 check task 1469's note
   't1469: off yyz2-d26u02' and the result files of fasth3-t1469, fasth3-t1536, fasth3-t1542, fasth3-dev1452/out.
3. Remove `/mnt/raid/smarton/fasth3-*` on the three boxes (only those), `ls -d` each, read change 8192's undo text
   (the check mirror under ~/.tt-project/check-mirrors on yyz2-d26u02), then close the changes:
   yyz2-d26u02 8072 8128 8147 8184 8192 8233 8236 8278 8279; yyz2-d35u08 7948 8000 8073 8146 8234 8250;
   yyz2-b20u20 7944.
4. Step 4 note with the per-box rows; step 5 only when Quad's row of yyz2-d30u08 or yyz2-c31u02 reads free and no
   render of ours is on it (task 1469's render is on yyz2-d30u08): stage, parity clip, then remove bean-off.

## Added 18:40 EST
- The wait: `tt-project/t1548/probe.sh [alias]` (read-only; exit 0 once the outage record has a covers value or is
  gone). At 18:37 EST all three boxes: no covers value.
- `end-d26u02-remote.sh`: the body for step 1 of the next step, fed to `bash -s` on yyz2-d26u02 under
  `ttp lock yyz2-d26u02 --` (parents first, TERM, 20 s, KILL, then the list of what is left). killscan: clean.
- Step 4 note posted 18:37 EST (it says 18:45 EST by mistake) with the per-box rows as they stand.
- Step 5: not done. Quad's rows of yyz2-d30u08 and yyz2-c31u02 both read busy at 18:31 EST (and task 1469's render
  is on yyz2-d30u08), so bean-off stays. Its first line is now a text of this task that names none of the ten boxes
  (the coordinator's first text is kept on line 2), so `fasth3-score-bean up` names none of them.
- Left alone on purpose: `bin/fasth3-checks-spill-ready` and `-ran` (read-only probes that name yyz2-d26u02),
  `delivery.checks_spill_hosts` (the user's setting), the machine list in project.json and the memory files.
- Obligation o612: progress recorded 18:35 EST; the receipt only after the folders are gone and the records closed.


## State at 18:42 EST 12-08 (run 5868, after the 4th compaction)

- Outage records of the three boxes got `covers: workloads` at 18:37 EST: clean-up ssh passes.
- yyz2-d26u02: six processes of tasks 1542 and 1536 ended by TERM at 18:39:00 EST (log `end-yyz2-d26u02.log`),
  none left at 18:39:22 EST. Note posted.
- Sizes inside the six folders on yyz2-d26u02: `du-yyz2-d26u02.txt`.
- Next, in this order: (1) copy the small result folders to `/home/smarton/fasth3/data/t1548-kept/<box>/`
  (d26u02: score/runs, checks/checks, t1536 ref-bf16-s42+detach, t1542 ref-lxr-fl-s44+detach, t1469 detach,
  dev1452 out+tmp+in+logs; d35u08: dev1452 out, jobs, tasks, detach, logs; b20u20: nothing),
  (2) remove the `/mnt/raid/smarton/fasth3-*` folders on each box (detached), `ls -d` after,
  (3) close the machine changes (d26u02: 8072 8128 8147 8184 8192 8233 8236 8278 8279; d35u08: 7948 8000 8073
  8146 8234 8250; b20u20: 7944), (4) final per-box `ttp note`, (5) bean-off stays unless Quad's row reads free,
  (6) obligation o612 receipt, result.json.


## State at 18:55 EST 12-08 (run 5868, after the 5th compaction)

- yyz2-b20u20: DONE. 36 files (2.7M) kept in `/home/smarton/fasth3/data/t1548-kept/yyz2-b20u20/`, sha256 equal to
  the box's (`kept-yyz2-b20u20.sha256`, `.check` empty), fasth3-dev1452 (78G) removed 18:50:03 EST,
  `verify-yyz2-b20u20.txt` at 18:50:46 EST: no folder, 0 FastH3 processes. Change 7944 closed.
- yyz2-d26u02 and yyz2-d35u08: detached jobs `clean-d26u02` and `clean-d35u08` (started 18:49:49 EST, each holds its
  box's lock): `clean-box.sh <alias> <folders>` = include-list rsync to `/home/smarton/fasth3/data/t1548-kept/<alias>/`,
  sha256 of every copied file checked on the box, then `remove-remote.sh` (refuses while a process uses a folder).
  Logs and rc files: `tt-project/state/runs/5868/clean-<box>.log|.rc`. Nothing is removed unless the check passes;
  a rerun resumes the copy.
- When a job has ended with rc 0: `verify-remote.sh` on the box (save `verify-<alias>.txt`), then close
  d26u02: 8072 8128 8147 8184 8233 8236 8278 8279; d35u08: 7948 8000 8073 8146 8234 8250.
- Change 8192 (check mirror `~/.tt-project/check-mirrors/ca47aa50289a6761.git` on yyz2-d26u02, 728M, in ttp's cache
  `/mnt/raid/smarton/ttproject-cache`, outside `fasth3-*`): remove only that mirror with the record's own undo and
  close 8192 if its `base/*` and `check/*` refs are FastH3's commits; else leave it and report it (record ends
  2026-12-15 09:39 EST). The other two mirrors there are never touched.
- Step 5 at 18:51 EST (`look-host.sh`, `look-yyz2-d30u08.txt`, `look-yyz2-c31u02.txt`): Quad's rows of both boxes
  read busy and tt-buddy's read not free, so nothing is staged and bean-off stays.
  yyz2-d30u08: 64 cores, load 5.4, 461 of 566 GB memory available, /mnt/raid 21T free, our folder fasth3-t1495.
  yyz2-c31u02: 64 cores, load 5.5, 486 of 566 GB available, /mnt/raid 774G free, no folder of ours; Quad: tray 4
  PCIe fault, others may not use it.
- Owed: final per-box `ttp note`, `ttp obligation receipt o612`, result.json with the per-box table and the line
  `CHECKS-OVERFLOW: none now - ...` (later candidate yyz2-d30u08; `ttp config FastH3 delivery.checks_spill_hosts
  '["yyz2-d30u08"]'` once it is staged).


## State at 19:00 EST 12-08 (run 5868): the three boxes are clean, the records closed

- yyz2-d26u02: job `clean-d26u02` rc 0 (`clean-yyz2-d26u02.log`): 219 files (621M) kept in
  `/home/smarton/fasth3/data/t1548-kept/yyz2-d26u02/`, sha256 equal (18:53:46 EST), six folders (445G) removed
  18:53:52-18:54:07 EST, `verify-yyz2-d26u02.txt` at 18:54:18 EST: no folder, 0 FastH3 processes.
  Change 8192: all 31 refs of the mirror `ca47aa50289a6761.git` were commits of FastH3's repo, no process named the
  mirror or the cache, none of the four `ttp-check.*` run folders borrowed its objects (`mirror-use.sh`,
  `mirror-use-yyz2-d26u02.txt`), so the record's own undo ran at 18:56:15 EST. The two other mirrors
  (`000967fb5f6e0c61.git`, `9eae3df550ea8a0a.git`) and the run folders were not touched.
  Closed: 8072 8128 8147 8184 8192 8233 8236 8278 8279.
- yyz2-d35u08: job `clean-d35u08` rc 0 (`clean-yyz2-d35u08.log`): 212 files (1.2G) kept, sha256 equal (18:55:44 EST),
  fasth3-dev1452 and fasth3-score (304G) removed by 18:56:02 EST, `verify-yyz2-d35u08.txt` at 18:56:40 EST clean.
  Closed: 7948 8000 8073 8146 8234 8250.
- yyz2-b20u20: as above (clean 18:50 EST, 7944 closed).
- `ttp machines change list <alias> | grep -ci fasth3` = 0 on all three. Final rows posted as a note at 18:58 EST.
- Step 5: nothing staged, bean-off stays. Quad's rows at 18:52 EST: yyz2-d30u08 busy (pid 3065222 = `job.sh` of
  `/mnt/raid/smarton/traytest-land-a10b975d-d30u08-1208T2322`, another team's tray test, started 18:26 EST;
  `look2-yyz2-d30u08.txt`), yyz2-c31u02 no (tray 4 PCIe fault, until DIIM-916). No process of ours ran on
  yyz2-d30u08 at 18:57 EST (folder fasth3-t1495 is there).
- Next step for a later task: once Quad's row of yyz2-d30u08 (or yyz2-c31u02) reads free:
  `bin/fasth3-score-bean stage <host>` detached, the parity clip, remove `state/fasth3-score/bean-off`, add the
  report-only reach check for the host to the harness schedules.

## Hand-off at 19:03 EST 12-08 (run 5868)

- result.json written: status done, all five cells named; score-host reads "none".
- Quad rows read again at 19:01 EST: d30u08 busy (run.sh pid 73627, no Quad task), c31u02 no (tray 4 PCIe, DIIM-916). Nothing staged, `state/fasth3-score/bean-off` stays.
- Next step (follow-up 1 of the hand-off): when the d30u08 row reads `free`, `bin/fasth3-score-bean stage yyz2-d30u08` detached, the parity clip, remove bean-off, add the reach check.
