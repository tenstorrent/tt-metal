# t1408 notes (landing checks under 5.0 min) - finished 2026-12-06 05:41 PST

Limits from the coordinator's update of 05:29 PST 12-06: step 3 only, harness check scripts only, no tree
edits, no install, no config change, no split. no_push.

- Cause: torch runs each large op on a thread per visible CPU (32); at host load 60-144 they wait on each other.
- Change (the only one): harness/checks/h3-host-tests.sh exports OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 unless
  the caller set them. Harness repo commit 1de3994e. Old script kept as harness/checks/h3-host-tests.sh.bak-1408.
- Undo: `mv tt-project/harness/checks/h3-host-tests.sh.bak-1408 tt-project/harness/checks/h3-host-tests.sh`
  (or `git -C tt-project/harness revert 1de3994e`).
- Measures, all on blx04 at the origin/ltx-rt tip 71afe9c2c8b1 (three pytest check scripts, run in turn):
  - before, 05:21-05:27 PST, load 60-128: ltx-unit 38.5 s, ltx-ref 50.3 s, h3-host 265.0 s, total 353.9 s
  - old again, 05:32-05:38 PST, load 84-144: 35.1 s, 38.1 s, 268.4 s, total 341.6 s
  - new h3-host in that same run, load 120: 26.3 s, 749 passed 3 skipped (old: 749 passed 3 skipped)
  - after the swap (live scripts), 05:39-05:40 PST, load 75-108: 33.8 s, 31.3 s, 20.0 s, total 85.0 s
  Logs: tt-project/state/runs/5066/{baseline,now,after}.*.log and ab1408.log.
- pytest-xdist is not in python_env; nothing was installed and no parallel run was added (not needed at 85 s).
- The two LTX check scripts are unchanged (LTX stop).
