# Task 2043: checks spill route "down" on yyz2-c31u02 (import:numpy)

## Cause (confirmed 19:46 PST 12-16)
- The stage on yyz2-c31u02 is sound: venv/bin/python (3.10.19) imports numpy 1.26.4; plain push checks pass there
  (tasks 2038 at 19:00, 2029 at 19:11, review 2042 run 8261 at 19:37 PST).
- Every `import:numpy` fail mark comes from a `ttp checks --tests <ids>` narrow run (new upstream option, 12-16).
  FastH3 sets no `checks.tests_cmd`, so ttp runs `python3 -m pytest <ids>` in its own checks env (python 3.10.12,
  pytest 8.4.2, no numpy): the tree's root conftest fails at `import numpy`. Same failure local on blx04 (2 s) and on
  the spill host (22-42 s), where it marks the host; the run then falls back to blx04, held by a live stream -> 306 s
  wait and the alert. Record: state/runs/8242/checks-narrow.json; runtime/ttp/testpick.py named_run.
- Review 2042's last spilled failure (19:43 PST) is another thing: 11 real failures in
  models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py (SDPAProgramConfig rejects matmul_math_fidelity /
  min_blocked_pack_tiles on the stage's ttnn build). Not an import fault.

## Plan
1. harness/checks/named-tests.sh (ids as args, stage's or python_env's python, --noconftest, the two plugins).
2. project.json checks.tests_cmd -> that script. Commit both by name in the harness repo.
3. `ttp detach restage-c31u02 --idle-ok "copies to the spill host" -- tt-project/harness/bin/fasth3-checks-stage yyz2-c31u02 --checks`
4. Proof: `ttp checks --tests <id>` spills to yyz2-c31u02 and passes; name the run.
5. spill-pre: message for a box with no stage record that must not be staged (d26u08); small test.
6. result.json with no_push, upstream follow-ups (tests default cmd marks host; no clear command; alert text).

## State
- 19:50 PST: nothing changed yet anywhere (no edits, no ledger entries, no detached jobs).
