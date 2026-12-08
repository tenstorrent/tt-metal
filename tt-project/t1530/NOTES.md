# Task 1530: Flash after-landing cuts as their own landing

State at 12:50 EST 2026-12-08 (run 5736).

## Done
- Land branch `ttp/t1530-flash-after-landing-cuts-branch-ttp-t148` (worktree `tt-project/worktrees/t1530`):
  head b633b2b7b0ecd8dea426cd7aa127b83fa602d40b = cherry-pick of ff0107c6dbff onto origin/ltx-rt 2ce6e4fc4156.
  One commit, 6 files under models/tt_dit/, +73/-76; `git range-diff` shows the patch equal to ff0107c6dbff.
- CPU: 55 passed in 13.11 s on the tree copy of the head (`runs/5736/cpucuts5.log`, script `runs/5736/cpu-cuts5.sh`,
  through `fasth3-cpu`). The new test `test_a_second_adopt_onto_a_folder_that_cannot_be_read_keeps_the_first`
  fails on base code 2ce6e4fc4156 (`runs/5736/cpubase5.log`: 1 failed, 31 deselected).
- `ttp slop --diff` clean. Ponytail lane on the exact head: pass, two notes left (`runs/5736/ponytail.json`).
- `ttp checks --target origin/ltx-rt --detach` started in run 5736; at 12:50 EST it still waited for a checks slot
  (host load). Read it with `ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/5736`.
- Tree copies for the device job (made with `tt-project/t1489/prep1489.sh`):
  `/home/smarton/fasth3/data/t1489/tree-b633b2b7b0ec` (head), `tree-2ce6e4fc4156` (base).
  `run1489.sh check` and the collect passed for b633b2b7b0ec / cuts5.

## Waiting
- Device job: sulphur's users-first hold on blx04 (`fasth3-blx04-users-first` exits 75; the hold file's expiry was
  moved from 12:42 EST to 13:45 EST). Nothing was submitted.

## Next steps
1. When `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-blx04-users-first` exits 0, from the project root:
   `ttp detach chain1530 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1489/chain1489.sh c5 b633b2b7b0ec cuts5 4x8`
   and hand off waiting on the retry_when it prints (standard tier: the next wake judges the result).
2. Verdict: `/home/smarton/fasth3/data/t1489/out/cuts5/e2e.json` says passed with the pytest summary line and
   clip_sha256 a995df8917310813ace676948fbdec45285e58ed2f5561995da253b93018698b (the base's). A different sha256:
   one base job `bash tt-project/t1489/chain1489.sh b2 2ce6e4fc4156 fit2 4x8-fl2va-6fwd-10s` (same detach form);
   if the cuts change the clip, stop, do not land, report both sha256.
3. Checks pass on b633b2b7b0ec, then hand off needs_review for the review to land it; after the landing
   `ttp note "landed: <hash> ... on origin/ltx-rt"`.
4. Clean-up: copy e2e.json and run.last.log of cuts5 into `tt-project/t1530/`, then run the undo of blx04 machine
   change 8235 (removes worktrees wt-cuts and wt-notes, both clean, and `/home/smarton/fasth3/data/t1489`) and
   `ttp machines change close 8235`; tp-commit `tt-project/t1489/c5.*`, `spec-c5.txt` and `tt-project/t1530/`.
