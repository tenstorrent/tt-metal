# Task 1463 notes (state at the end of run 5425, 2026-12-07 about 20:40 PST)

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

What runs
- Step 2: ONE blx04 job on ddc859a8060c, job 777 (600 s preemptable), chain `c1463c` (launcher detached as `c1463d` in run
  5425), arms `e2e3c` (the device test case) then `flashw3c` (H0, adopt, F1, release, H1, adopt, F2; no hand clear, no warm
  repeats). W2 did not fit in the one job; its rows stay job 767's on the head before the fix.
- Post step: detached as `after1463d` (run 5425): `post1463.sh 3` writes `/home/smarton/fasth3/data/t1463/post3/summary.txt`.
- Wait: `probe1463.sh` (exit 0 once `runs/5425/after1463d.rc` exists). On pass the daemon runs `final1463d.sh`: it writes the
  done hand-off only on a clean pass (chain rc 0, post rc 0, tree ddc859a8060c, device test passed, state checks ok, H1 = H0,
  F2 = F1, four clips equal job 748's latents and mp4); else it exits 3 and a run wakes.

On a wake (final1463d.sh exited non-zero)
- Read `head -c 3000 /home/smarton/fasth3/data/t1463/post3/summary.txt`, `out/e2e3c/e2e.json`, `c1463c.results`.
- A rig failure: at most one more blx04 job (600 s preemptable, never 1200), then the hand-off. A miss of the head itself
  goes to the coordinator with its numbers; no new fix round.
- Hand-off as `final1463d.sh` writes it: final sha, added lines by file (879), the checks line, and the line that the swap
  rows are from the head after the fix.
