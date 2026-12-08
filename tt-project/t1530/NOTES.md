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

## Waiting (run 5758, 13:20 EST)
- Checks passed on b633b2b7b0ec against origin/ltx-rt 2ce6e4fc4156 (`tt-project/state/runs/5736/checks.json`:
  4 checks, h3-host-tests 799 passed, 3 skipped).
- Device job submitted at 13:15 EST: blx04 broker job 190 (preemptable, 600 s), chain c5, label cuts5, started as
  `ttp detach chain1530` in run 5758 (log and rc: `tt-project/state/runs/5758/chain1530.log`, `chain1530.rc`;
  chain state `tt-project/t1489/c5.state`). It was 7th in the queue behind six other FastH3 jobs.
- Wait check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5758/chain1530.rc`.

## Next steps
1. Done: the chain is submitted (see Waiting). Do not start it again; relaunching the same command adopts job 190.
2. Verdict: `/home/smarton/fasth3/data/t1489/out/cuts5/e2e.json` says passed with the pytest summary line and
   clip_sha256 a995df8917310813ace676948fbdec45285e58ed2f5561995da253b93018698b (the base's). A different sha256:
   one base job `bash tt-project/t1489/chain1489.sh b2 2ce6e4fc4156 fit2 4x8-fl2va-6fwd-10s` (same detach form);
   if the cuts change the clip, stop, do not land, report both sha256.
3. Checks have passed on b633b2b7b0ec (run 5736): hand off done for the review to land it; after the landing
   `ttp note "landed: <hash> ... on origin/ltx-rt"`.
4. Clean-up: copy e2e.json and run.last.log of cuts5 into `tt-project/t1530/`, then run the undo of blx04 machine
   change 8235 (removes worktrees wt-cuts and wt-notes, both clean, and `/home/smarton/fasth3/data/t1489`) and
   `ttp machines change close 8235`; tp-commit `tt-project/t1489/c5.*`, `spec-c5.txt` and `tt-project/t1530/`.

## Run 5769 (13:45 EST): first proof passed, then ltx-rt moved; proof redone on the rebased head
- First device proof, head b633b2b7b0ec on 2ce6e4fc4156: blx04 job 190 passed,
  `1 passed, 4 warnings in 137.16s (0:02:17)`, job 146 s, clip sha256
  a995df8917310813ace676948fbdec45285e58ed2f5561995da253b93018698b = the base's (`cuts5-e2e.json` here).
- origin/ltx-rt then moved to 48f9f6a47a13 (Flash: no table floor on the unpadded path, a keyframes test). The cuts
  commit was rebased onto it: head **daba1be9758b** (task branch). One conflict, in
  `models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py`: kept the cuts' `_table_floor_rows()` assertion and
  ltx-rt's two `bucket_denoise` lines; kept `from unittest.mock import MagicMock` (ltx-rt's new test uses it).
  Range-diff against b633: `tt-project/state/runs/5769/range-diff.txt`. Diff against ltx-rt: 6 files, +73/-75.
- On daba1be9758b: 56 CPU tests passed (the 55 plus ltx-rt's new one; `runs/5769/cpucuts6.log`), slop clean,
  ponytail pass (`runs/5769/ponytail.json`), `run1489.sh check`, collect and device-lint passed.
- Device job for daba1be9758b: blx04 broker job 200 (chain c6, label cuts6), started as `ttp detach chain1530b` in
  run 5769 (`tt-project/state/runs/5769/chain1530b.log`, `.rc`; state `tt-project/t1489/c6.state`).
  Verdict file: `/home/smarton/fasth3/data/t1489/out/cuts6/e2e.json` (passed, tree daba1be9758b..., clip sha256 a995...698b).
- Checks on daba1be9758b against origin/ltx-rt started detached in run 5769
  (`ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/5769`).

### Next
1. Read cuts6/e2e.json and the checks result. If the clip sha256 differs: one base job on 48f9f6a47a13
   (`chain1489.sh <case> 48f9f6a47a13 fit2 4x8-fl2va-6fwd-10s` after `prep1489.sh 48f9f6a47a13 <worktree>`).
2. If ltx-rt moved again: rebase; if no conflict outside the test file, the proof on daba stands by composition only if
   the reviewer accepts it, else one more job.
3. Clean-up (after the proof): copy cuts6 e2e.json here, undo of machine change 8235, `ttp machines change close 8235`,
   tp-commit `tt-project/t1489/c5.*`, `c6.*`, `spec-c5.txt`, `spec-c6.txt` and this folder.
4. Hand off for the review to land daba1be9758b; after it: `ttp note "landed: <hash> ... on origin/ltx-rt"`.

## Wait handed to the daemon (run 5769, about 14:05 EST)
- blx04 job 200 (chain c6, label cuts6, head daba1be9758b) is queued behind jobs 194-199.
- `finish1530.sh` here is the wait's `on_pass_cmd`: it checks chain rc 0, `out/cuts6/e2e.json` (passed, tree = the head,
  clip sha256 = a995...698b, the clip re-hashed), checks passed on the head, origin/ltx-rt still 48f9f6a47a13 and no
  run1489 job left in the broker; then it saves the verdict files here, does the clean-up (undo of machine change 8235,
  closes it), commits these notes and writes the `done` hand-off. On any difference it prints one line, exits 3 and
  removes nothing: then a worker reads that line and judges (sha256 differs: one base job on 48f9f6a47a13, label fit2,
  key 4x8-fl2va-6fwd-10s, after `prep1489.sh 48f9f6a47a13 <worktree>`; ltx-rt moved: rebase and prove again).
- Its checks were tried on stand-in files against the first proof (cuts5): pass path, a wrong checks head, a chain rc 1.

## Finished model-free (14:25 EST, finish1530.sh)
- Device job on daba1be9758b: blx04 job 200, `1 passed, 4 warnings in 126.99s (0:02:06)`, job 136 s, clip sha256 a995df8917310813ace676948fbdec45285e58ed2f5561995da253b93018698b = the base's
  (`cuts6-e2e.json`, `cuts6-run.last.log` here). Checks passed on the same head (`runs/5769/checks.json`).
- Clean-up done: worktrees wt-cuts and wt-notes removed (branches ttp/t1489-cuts and ttp/t1489-notes kept in git),
  /home/smarton/fasth3/data/t1489 removed (2.4G), blx04 machine change 8235 closed.
- Left: the review lands daba1be9758b; then the note `landed: <hash> ... on origin/ltx-rt`.

## Run 5787 (14:35 EST): the hand-off check asked for the new tests' failing run on the base
- `test_a_second_adopt_onto_a_folder_that_cannot_be_read_keeps_the_first` (the head's test file over the code of base
  48f9f6a47a13, tree copy from `git archive`, through `fasth3-cpu` with run 5769's cpu-cuts6.sh): `1 failed in 0.67s`,
  at the last assert: after the refused second adopt `_flash_config` and `flash_dir` are the second folder's
  (`cpubase7.log` here). On head daba1be9758b it passes (56 passed, `runs/5769/cpucuts6.log`).
- `test_flash_end_to_end` is not a new test: the cuts drop its three parametrize lines and its ref2va branches, so its
  def line changed. It passes on the base as `[blackhole-4x8-fl2va-6fwd-10s]` and on the head as `[blackhole-4x8]`
  with the same clip sha256; it is the equal-clip proof and cannot fail on the base.
- origin/ltx-rt is still 48f9f6a47a13; head daba1be9758b unchanged. Left: the review lands it, then the `landed:` note.
