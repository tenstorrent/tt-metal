# Task 1972 notes (ErosMax 3 + 2 LCM first + last 10 s: per-cell default for MINIMAX_H3_LCM_DEVICE_STEP)

## Pass rule of the CPU read (written 06:52 PST 12-16, before any clip was opened)
Task 1965's six clips (off / on, seeds 42-44), model-free measures beside ltx_eval.py: still-pixel flicker, and
first-frames luma and detail against the start picture at frames 0, 8, 24, 120.
Rule: per measure, on is not worse than off by more than off's own seed-to-seed spread (max - min over seeds 42-44).
Table head line: 'luma lines are read on raw clips; the serving host corrects them for users'.
A miss: do not land; report with the frames.

## State 07:04 PST 12-16 (run 7912)
- Code commit cefd938a0909 on the task branch (base d2770f22abba = origin/ltx-rt): policy.LCM_DEVICE_STEP_ON +
  policy.lcm_device_step (reuses _lists), resolved once in _denoise_and_decode as
  `not self.trace_denoise and lcm_device_step(...)` (trace gate read from the pipeline), flag `lcm_on_device` passed
  down to _denoise. Two docstring lines of _denoise out; fp32 row copies left (taking them out is more code).
- Tests: test_policy...::test_the_lcm_step_runs_on_the_device_by_default_only_for_the_listed_erosmax_job and
  test_decode_order...::test_a_traced_pipeline_never_steps_lcm_on_the_device pass; the second fails ([True] == [False])
  with the pipeline gate taken out. 5 affected files: 480 passed, 1 skipped (clip-4.log).
- Test env: scratch/env.sh (build 91b739f8f40b; eead2da1685c lacks ttnn/comparison.py).
- Commit made with SKIP=check-models-do-not-import-tests,prefer-expect-error: both fail on lines already on ltx-rt
  (tools/diffvae_bench.py:756, test_policy_minimax_h3.py:1187), none mine.
- Coordinator updates taken: 06:43 (note to sulphur: no user clip takes the cell, no key to set), 06:49 (1965 review
  passed; trace gate mine; gap row beyond-list + owners), 06:59 (a served cell = one more row in LCM_DEVICE_STEP_ON
  + one test line; say so in hand-off; 3+1 Euler recipe already steps on the device, switch changes nothing there).

## Next
1. CPU read of 1965's six clips on yyz2-c31u02 (rule above).
2. Kit in tt-project/t1972 (copy of 1965's, arm A = key unset, arm B = "0", neighbour clip), staged tree
   /home/smarton/fasth3/data/t1972/tree-cefd938a0909, ledger entry, device-lint, one blx04 broker job.
3. Gate, land (land branch, ttp checks --target origin/ltx-rt, ponytail, ttp push), landed note, gap row, sulphur note.

## 1965 evidence
- rows: /home/smarton/fasth3/data/t1965/out/a2-1/rows.jsonl (and a1-1). On shas round 1: a0e6f386d7 / af3fbe1dd1 /
  8497d0d63d (seeds 42/43/44); round 2: 7ff2be3a68 / fca8577f88 / e22d5fd3a3. Off shas = task 1962's.
- clips: /home/smarton/fasth3/private/lcm-device-step-1965/ ; kit: /home/smarton/fasth3/data/t1965/job/

## State 07:14 PST 12-16 (after the 5th compaction)
- Code commit: cefd938a0909 (the one to land, alone). Tests: 480 passed, 1 skipped on the five affected files.
- CPU read: first try ended with 3 (no python with numpy, PIL and scipy in checks-env on yyz2-c31u02); `cpu-read-remote.sh`
  now tries /mnt/raid/smarton/fasth3-checks/venv first. Running detached as `cpuread2`
  (`$TTP_RUN_DIR/cpuread2.rc`, run 7912); rows land in `tt-project/t1972/cpu-read/*.jsonl`. Judge by the rule above.
- Device kit (tt-project/t1972/, from task 1965's): `drive1972.py` (arm `on` = key unset = arm A; arm `off` = key "0" =
  arm B; same order and pictures as 1965, then the neighbouring job `nb`: the same request at 6 s, 158 frames, seed 42,
  pictures moved 200, key unset), `run1972.sh <budget> <label>` (process 1 on data/t1972/tree-cefd938a0909: A/B + nb;
  process 2 on data/t1965/tree-d2770f22abba: nb alone into `<out>/nb-base`), `chain1972.sh <name> <label>:<tries>`
  (budget 560, TIMEOUT 590), `blx04-submit.sh`, `env1972.yaml`.
- Next: stage tree + kit under /home/smarton/fasth3/data/t1972 (ledger entry), device-lint, occupancy, `check` mode,
  `ttp detach chain1972 --idle-ok "waits on the blx04 broker" -- bash .../chain1972.sh c1 a:2`. Then compare shas:
  arm `on` = 1965 a2 on shas, arm `off` = 1965 off shas, nb sha head = nb sha base; then land (see above).
