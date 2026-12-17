# Task 2043: checks spill route to yyz2-c31u02 (import:numpy)

State as of 19:56 PST 12-16 (run 8267).

## Cause (confirmed)
The stage on yyz2-c31u02 is sound (python 3.10.19, numpy 1.26.4; plain push checks passed there at 19:00, 19:11,
19:37 PST). Every `import:numpy` mark came from a `ttp checks --tests <ids>` run: FastH3 had no `checks.tests_cmd`,
so ttp ran `python3 -m pytest <ids>` in its own checks python (env de551eb1b2a5538c, no numpy); the tree's root
conftest failed at `import numpy`, on the spill host too, which marked the host; the run fell back to blx04, held by
a live stream: the 306 s wait and the alert. Record: tt-project/state/runs/8242/checks-narrow.json.

## Done
- harness commit 0eaeadd1: `checks/named-tests.sh` + `checks.tests_cmd` in project.json (runs the named ids with
  FASTH3_CHECKS_PY, --noconftest, the fixture and stub plugins).
- `fasth3-checks-stage yyz2-c31u02 --checks`: STAGE_OK 19:52:04 PST (run dir restage-c31u02.log, rc 0).
- /mnt/raid on c31u02: 880G, 135G free.
- Local trial on the ltx-rt tip (worktree tt-project/worktrees/t2043-proof, 0f426385c2fe): 12 passed in 6.4 s.
- Step 4 (import pre-check in spill-pre): skipped; fasth3-checks-stage writes the stage record only after its own
  IMPORT_OK (torch, pytest, ttnn through the wrapper), and the fault was ttp's command, not the stage.

## Done after 19:56 PST
- Ledger: change #11267 on yyz2-c31u02 (named-tests.sh in the stage; undo none, inside #8347's folder).
- Proof: `ttp checks --tests models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py::test_served_canvases_are_unique_and_ordered
  --target origin/ltx-rt --host yyz2-c31u02` on ltx-rt tip 0f426385c2fe: ran on yyz2-c31u02 through named-tests.sh,
  1 passed in 2.37 s, whole run 36 s, 19:55 PST (tt-project/state/runs/8267/checks.log, checks-narrow.json).
- Fail marks: `ttp checks --spill-back yyz2-c31u02`: "was not quarantined". No command removes rows of
  checks-spill-fails.json; none is needed: a row counts only for its head and commands hash (the commands changed
  with checks.tests_cmd), and an import failure keeps no host off. File left as it is.
- harness commit 09702363: spill-pre NO_STAGE (d26u08 refused before any login, no pointer to fasth3-checks-stage)
  with a test; harness commit 5106895a: test for named-tests.sh. 21 passed in bin/tests/test_fasth3_checks_spill.py.
- Proof worktree removed.

## Left
Nothing: hand-off written in run 8267's result.json (no_push).
