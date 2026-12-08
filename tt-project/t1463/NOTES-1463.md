# Task 1463 notes (state at the end of run 5469, 2026-12-07 about 21:48 PST)

Land head: branch `t1463-land` = `ddc859a8060ce242068819d82414155ab47a401f` (5335e68f5e7e + the release() fix), local, not
pushed. The push is re-review task 1457's. The worktree stays on the task's own branch at the same commit.

What is settled
- Outcome (b): the on-device float32 two-time mix darkened Flash (-1.28 / -1.11 / -0.34 grey levels at frames 8 / 24 / 120,
  job 716); the host float64 mix matches the author's clip (0.00 / +0.02 / +0.45, jobs 716 and 748).
- Head before the fix (5335e68f5e7e), jobs 748 and 767: `/home/smarton/fasth3/data/t1463/post2/summary.txt` (W1, rule 5.6,
  W2 by state, row Y). Job 767's device test arm ended with a rig error (pytest rc 4, the id was asked with NOTSET):
  `job767-e2e-tail.txt`. `run1463.sh` now selects the test with `-k`.
- Coordinator's order of 19:50 PST, step 1: `release()` clears `_time_embedder_states` (ddc859a8060c, +4 lines, one CPU test
  that fails without it). Ponytail lane on the exact head: pass (`tt-project/state/runs/5425/ponytail.json`).
- Step 2, first job: blx04 job 777 (chain `c1463c`, key 1) ended `failed exit 7` (the rig's "part of the plan kept"). Its
  first arm `e2e3c`, the device test case, used the whole 564 s in cold kernel compiles of the test's own warm-up (1992
  compiles; audio decode warm-up at 4 of 12 lengths after 2 min 12 s) and was cut (pytest rc 124); arm `flashw3c` (the swap)
  never started. No FAILED, Traceback or exception line: `job777-e2e-tail.txt`. A time limit of the rig, not a miss of the
  head. `out/e2e3c/arm.ok` exists, so later jobs with label `wx3c` skip the device test.

What runs (started again in run 5469 after the reboot of blx04 at 21:36 PST, 12-07)
- The reboot ended everything run 5452 had detached: the chain (its second job was never submitted: 34 refused submits
  under sulphur's test hold), the post step and the push checks (rc 143). The broker's line held no job of this task.
  The chain's EXIT trap left a false `c1463c.done` = 0: moved to `c1463c.done.run2`.
- The ONE more blx04 job allowed after a rig failure: chain `c1463c` again with job cap 2 (launcher detached as `c1463f`,
  21:43 PST; input check and CPU collect ok), label `wx3c`, so only arm `flashw3c` runs: H0, adopt, F1, release, H1,
  adopt, F2, with no hand clear. Key `c1463c.3`. At 21:44 PST the submit was refused while sulphur's test hold
  (`/home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04.test-hold`) is on the box; the chain retries each
  minute by itself (1000 tries).
- Post step: detached as `after1463f`: `post1463.sh 3` writes `/home/smarton/fasth3/data/t1463/post3/summary.txt`
  (until then that file is job 777's).
- Push checks for the head: `ttp checks --detach --target origin/ltx-rt` (run 5469; not waited on).
- Wait: `probe1463f.sh` (exit 0 once `runs/5469/after1463f.rc` exists, or the launcher ended with no chain result). On
  pass the daemon runs `final1463f.sh`: it writes the done hand-off only when the chain and the post step ended 0, the
  job is not 777 and ran tree ddc859a8060c, the state checks are ok, H1 = H0, F2 = F1 and the four clips equal job 748's
  latents and mp4. The device test case goes into that hand-off as not finished (cell `invalid:`, a `continue:`
  follow-up). Else it exits 3 and a run wakes.
- If the box reboots again before the job ran: move a `c1463c.done` the trap left aside, copy probe/final to a new
  letter with the new run's folder, and start the three again as above (launcher line in `ttp task FastH3 show 1463`
  notes of run 5469, or `runs/5469/detached.json`).

On a wake (final1463f.sh exited non-zero)
- Read `head -c 3000 /home/smarton/fasth3/data/t1463/post3/summary.txt` and `c1463c.results`.
- No more blx04 job of this task once a job after 777 has run: the one extra is used. A rig failure again, or a miss of
  the head itself (H1 not H0, F2 not F1, a state check not ok), goes to the coordinator with its numbers; no new fix round.
- Hand-off fields as `final1463f.sh` writes them (`T1463_DRY=1 TTP_RESULT=<file> bash final1463f.sh` prints its text):
  final sha, added lines by file (879), the checks line, the line that the swap rows are from the head after the fix.

## Run 5482 (22:20 PST 12-07): the hand-off scan
The hand-off check sent the done hand-off back for the de-slop scan (models: magic +4). No code change: the four literals in pipeline_minimax_h3_flash.py (freq_dim 256, max_period 10000.0, freq_dim // 2, ndim == 2) are answered in result.json of run 5482 and stay. Head unchanged: t1463-land ddc859a8060c. New tests rerun: 19 passed on the head; 1 failed on the code of 5335e68f5e7e, 5 failed on the code of 10155687b2b4. Checks started again in run 5482, parked on host load, not waited on.
