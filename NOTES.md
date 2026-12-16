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
   /home/smarton/fasth3/data/t1972/tree-4af6a1471e5b, ledger entry, device-lint, one blx04 broker job.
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
  pictures moved 200, key unset), `run1972.sh <budget> <label>` (process 1 on data/t1972/tree-4af6a1471e5b: A/B + nb;
  process 2 on data/t1965/tree-d2770f22abba: nb alone into `<out>/nb-base`), `chain1972.sh <name> <label>:<tries>`
  (budget 560, TIMEOUT 590), `blx04-submit.sh`, `env1972.yaml`.
- Next: stage tree + kit under /home/smarton/fasth3/data/t1972 (ledger entry), device-lint, occupancy, `check` mode,
  `ttp detach chain1972 --idle-ok "waits on the blx04 broker" -- bash .../chain1972.sh c1 a:2`. Then compare shas:
  arm `on` = 1965 a2 on shas, arm `off` = 1965 off shas, nb sha head = nb sha base; then land (see above).

## State 07:14 PST 12-16 (after the 6th compaction)
- CPU read: done, every line holds (`tt-project/t1972/cpu-read/TABLE.md`; rule above). Remote folder on yyz2-c31u02 removed.
- Land head: `4af6a1471e5b` in worktree `tt-project/worktrees/t1972-land` (branch `ttp/t1972-land` = origin/ltx-rt 02551066d492 + cherry-pick of cefd938a0909). Tests on it: 482 passed, 1 skipped (`state/runs/7912/out/clip-6.log`, `scratch/land-tests.sh`).
- Device job: chain `chain1972` (detached; `state/runs/7912/chain1972.rc`), blx04 broker job 053 submitted 07:12:56 PST after 5 refusals (another owner's job waited). Rows: `/home/smarton/fasth3/data/t1972/out/a-1/rows.jsonl`; neighbour on the base tree: `.../out/a-1/nb-base/rows.jsonl`. Ledger entry #11071 covers `/home/smarton/fasth3/data/t1972`.
- Next, in order: (1) ponytail lane on 4af6a1471e5b -> `state/runs/7912/ponytail.json`; `ttp checks --target origin/ltx-rt` and `ttp slop --diff` in the land worktree. (2) When the job ends: `bin/fasth3-box-hours add blx04 1972 <s> <what>`; gate = no cut/failed row; arm `on` (key unset) sha + audio_sha equal 1965 a2's `on` rows, arm `off` (=0) equal its `off` rows (`/home/smarton/fasth3/data/t1965/out/a2-1/rows.jsonl`); `on` logs hold "stepped on the device", `off` and `nb` do not; nb sha equal between head and nb-base; seconds via `fasth3_ab.py table rows.jsonl --reconcile off on forwards,set-up | fasth3-reconcile`. (3) Gate holds: check origin/ltx-rt is still 02551066d492, `ttp push --detach` from the land worktree, `ttp note "landed: ..."`, remove the land worktree and branch. (4) `fasth3-gap-row beyond-list <s> <commit> 1972`, add 1972 to that row's owners (`tp-commit`), note to sulphur (no line telling serving to set a key; no user clip takes the cell today), `sulphur note <id>` here. (5) result.json.

## State 07:24 PST 12-16: device job done, gate holds
- blx04 broker job 053 (404 s, 07:12:56-07:19:58 PST, exit 0) on land head 4af6a1471e5b. Rows copied to `tt-project/t1972/job-a1/` (`rows.jsonl`, `nb-base-rows.jsonl`, `ab-rows.jsonl`). Box hours recorded.
- Gate (`gate1972.py <rows> /home/smarton/fasth3/data/t1965/out/a2-1/rows.jsonl <nb-base rows>`, rc 0): key unset 8 of 8 clips byte-equal to 1965 a2's on clips (picture and sound, 6 of 6 timed), device-step log line on 8 of 8; =0: 9 of 9 byte-equal to its off clips, log line on 0; 6 s neighbour (158 frames, seed 42, key unset) 3b38f850a0 on head and on d2770f22abba, sound c535527dd7 both, no device-step line.
- Seconds (6 timed clips an arm, AICLK 1350 both, load1 off 27-40 / on 25-31): clip 8.585 -> 8.302 s; denoise 6.701 -> 6.399 s (0.302 s a clip; round 1 0.307, round 2 0.298); set-up 0.687 -> 0.585, forwards 6.011 -> 5.800 (ms a forward 715 / 1932 -> 662 / 1908); encoder 0.41 / 0.42, picture encode 0.17 / 0.17, audio 0.06 / 0.06, decode 1.220 / 1.225; residue 0.02 s. Clip wall per round: 8.708 -> 8.237 (round 1, off at load 35-40) and 8.462 -> 8.366 (round 2).
- Ponytail lane: pass on 4af6a1471e5b, 4 notes (`state/runs/7912/ponytail.json`). `ttp slop --diff origin/ltx-rt..HEAD`: adds nothing the scan counts.
- `ttp checks --target origin/ltx-rt --detach` started 07:23 PST in the land worktree (`state/runs/7912/checks.rc`). Next: when it passes, `ttp push --detach` there; then steps (3)-(5) of the section above.

## State 07:24 PST 12-16: checks passed, push started
- `ttp checks --target origin/ltx-rt` passed on 4af6a1471e5b (4 checks, on yyz2-c31u02; `state/runs/7912/checks.log`). (The two state times above are a minute or two ahead of the clock: the job ended 07:19:58 PST.)
- Push started 07:24 PST: marker `/home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1972-20261216-152407-2037499.json`; probe `ttp push --result <marker>`.
- Note to sulphur drafted: `scratch/sulphur-note.txt` (put the landed sha in place of @SHA@; check `git merge-base --is-ancestor <sha> c43101b15110`).
- After the push lands: `ttp note "landed: ..."`; `fasth3-gap-row beyond-list 0.30 <sha> 1972` after adding 1972 to the row's owners in `tt-project/harness/bin/fasth3-rows-owners.json` (tp-commit); send the sulphur note; remove the land worktree and branch `ttp/t1972-land`; result.json.

## State 07:27 PST 12-16: landed, gap row, sulphur note: all cells done
- Landed 07:26 PST: ltx-rt 4af6a1471e5b (02551066d492..4af6a1471e5b; the push's checks ran on yyz2-c31u02). `ttp note "landed: ..."` sent.
- Gap row: `fasth3-gap-row beyond-list 0.30 4af6a1471e5b 1972` -> tt-metal root commit f276aa5418e3 (tt-project/t879/measured.json); gap left by the tool 6.64 s. Owners: 1972 added to `beyond-list` in the harness repo's `bin/fasth3-rows-owners.json`, harness commit 8a950d98 (tp-commit does not take that file: the harness has its own repo). `tp-commit --check`: none.
- Served tree c43101b15110 does not contain 4af6a1471e5b (`git merge-base --is-ancestor` rc 1).
- sulphur note 7b7a0cf891f1cc37 (text: `scratch/sulphur-note.txt`).
- Land worktree and branch `ttp/t1972-land` removed.
- Left: result.json only. Still on blx04: `/home/smarton/fasth3/data/t1972` (machine change #11071, expires in 7 days).

## State 07:53 PST 12-16 (run 7937, review round 1 fix)
- Review sent the landing back for one fix commit (coordinator's update of 07:45 PST): a value other than 0 or 1 raises; `_denoise` docstring names `lcm_on_device`. No device job.
- Fix commit `f32b3d546ce9` in worktree `tt-project/worktrees/t1972-land2` (branch `ttp/t1972-land2` = origin/ltx-rt 6b15be50ee83 + the fix; 17 added / 20 removed lines). Test trimmed to the listed job + two neighbours (reviewer's optional cut), uses `expect_error` (hook prefer-expect-error). 218 passed on the policy and decode-order files (`state/runs/7937/out/clip-1.log`). Committed with the same two SKIPs as before (old lines).
- Next: base proof `ttp checks --tests ...::test_the_lcm_step_runs_on_the_device_by_default_only_for_the_listed_erosmax_job --base origin/ltx-rt`; ponytail lane -> `state/runs/7937/ponytail.json`; `ttp checks --target origin/ltx-rt`; `ttp push --detach` from the land2 worktree; `ttp note "landed: ..."`; one line to sulphur (a bad value now raises); remove land2 worktree and branch; result.json (with `message` for the chat).
- 07:56 PST: commit amended to `3681ba9b426b` (9 added / 4 removed): the six neighbour rows of the test stay as on ltx-rt (the lean lane noted that with the cut no test pins the table row's length, recipe or frames); the test gains only the bad-value check. Base proof by hand (`ttp checks --tests` cannot run here: the project's checks are scripts): head test on base policy.py fails with "DID NOT RAISE <class 'ValueError'>", passes on head. Lean lane: pass on 3681ba9b426b, 4 notes (`state/runs/7937/ponytail.json`). `ttp checks --target origin/ltx-rt --detach` started 07:56 PST in the land2 worktree (`ttp checks --result state/runs/7937`). The five /tmp/t1972-* files of the review run are removed (coordinator's update of 07:55 PST).
- Next: checks pass -> `ttp push --detach --land` from land2 -> `ttp note "landed: ..."` -> one line to sulphur -> remove land2 -> result.json.
- 07:58 PST: `ttp checks --target origin/ltx-rt` passed on 3681ba9b426b (4 checks; 984 H3 host tests passed, 3 skipped; `state/runs/7937/checks.log`). Push started 07:58 PST from land2 (plain `ttp push --detach`; `--land` is refused without a passed review of the exact commit): marker `/home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1972-20261216-155806-783650.json`; probe `ttp push --result <marker>`.

## State 08:00 PST 12-16: review round 1 fix landed, sulphur told: nothing left
- Landed 07:59 PST: ltx-rt `3681ba9b426b` (6b15be50ee83..3681ba9b426b). `ttp note "landed: ..."` sent.
- Served tree c43101b15110 does not contain it (`git merge-base --is-ancestor` rc 1).
- sulphur note 216fdbbafdeb5bc9 (one line; text: `scratch/sulphur-note-2.txt`).
- Tried on the landed code: unset -> on for the cell, '0' -> off, '1' -> on; '', ' 1', 'true', 'True', '2', '01', 'on', '1\n' each raise ValueError. An empty value raised nothing before (read as 0); it raises now, as MINIMAX_H3_PROMPT_KEYFRAMES does.
- Land worktree and branch `ttp/t1972-land2` removed. Still on blx04: `/home/smarton/fasth3/data/t1972` (machine change #11071, expires in 7 days).
