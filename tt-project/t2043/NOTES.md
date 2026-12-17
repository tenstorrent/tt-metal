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

## Next (in order)
1. Ledger: `ttp machines change add yyz2-c31u02 "checks/named-tests.sh added to the stage ..." --undo "none: inside
   the stage folder change #8347 removes"`.
2. Proof: in the proof worktree `ttp checks --tests models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py::test_served_canvases_are_unique_and_ordered
   --target origin/ltx-rt --host yyz2-c31u02`; read its log for the host and named-tests.sh; name the run.
3. Fail marks: only `ttp checks --spill-back yyz2-c31u02` / what ttp provides; else leave checks-spill-fails.json.
4. spill-pre: NO_STAGE = {"d26u08": ...} with an early exit 75 in main() after the withdrawn check (modes "" and
   --box, when no stamp), message "none is made there"; one test in bin/tests/test_fasth3_checks_spill.py; commit.
5. Remove the proof worktree; tp-commit --check; result.json with no_push; follow-ups (upstream: --tests default
   marks the host; SDPAProgramConfig kwargs gap of the stage's ttnn in test_minimax_h3_mm_fidelity.py; d26u08 proposal).
