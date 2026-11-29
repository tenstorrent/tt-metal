# t1001: low-res first 3 of 4 forwards by default (10Eros-Max v1.0 Turbo, 10 s text, 4 forwards)

State at 18:05 PST 11-28 (run 3570).

## Done

- Code commit `f278279b4dc37fc3101c023f9013ce9d66baf0af` on branch `ttp/t1001-low-res-first-3-of-4-steps-on-by-default`
  (worktree `tt-project/worktrees/t1001`), on origin/ltx-rt tip cc5324750d4: table row
  `(EROS_MAX_V1_TURBO, 72, 48, 84, 4): (3, "2/3")`, comment with the switches, test column. +12/-11, 2 files.
- Host tests: 34 passed on the head (`test_lowres_steps_minimax_h3.py` and the other named ones); on the base
  pipeline the new case `[3b00e4c4...-72-4-3]` fails (1 failed, 3 passed).
- `ttp checks --target origin/ltx-rt`: 4 checks passed on f278279b4dc3 (run 3570 `checks.log`; its rerun of the added
  test was skipped because its unit-test script collects none of them: I ran it by hand, above).
- Lean-code check on the exact head: pass (run 3570 `ponytail.json`).
- Earlier default by hand: `MINIMAX_H3_LOWRES_STEPS=2` needs `MINIMAX_H3_LOWRES_SCALE=2/3` with it (STEPS alone runs
  at scale 1/2). The comment in the code and the job's arm say so.

## Running

- Chain `chain1001` (detached, pid 1406248, run 3570): `bash tt-project/t1001/chain1001.sh f278279b4dc3...`.
  It waits for `fasth3-box-health blx04` (blx04 was paused for tt-buddy's broker update, due to end by 19:30 PST),
  then submits one broker job (`run1001.sh`, limit 600 s, budget 570, preemptable; up to 3 tries only when a user's
  job preempted it; it resumes with the arms left).
- Wait check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/3570/chain1001.rc`
- Chain files here: `chain1001.results` (job id, exit), `chain1001.done` (0 = the job ended 0), `chain1001.log`.
- Job output: `/home/smarton/fasth3/data/t1001/out/f278279b4dc3/` (`results.jsonl`, `setup.jsonl`, `done`,
  `batch/run.log`). Data folder is in blx04's change ledger (#6609, expires 12-05).
- The job: one model load, base clip, then arms as blocks `3` (no switch), `2` (STEPS=2 + SCALE=2/3), `0` (STEPS=0):
  1 untimed clip + 3 timed each; no export. It asserts the log line of each clip (`3 of 4` / `2 of 4` / none) and
  that arm 3's timed clips compiled 0 programs and captured 0 traces.

## Next steps

1. `cat tt-project/t1001/chain1001.results`; `python3 tt-project/t1001/sum1001.py <out>/results.jsonl`;
   `python3 tt-project/t1001/fasth3_ab.py table <out>/results.jsonl`, and
   `... table <out>/results.jsonl --reconcile 2 3 forwards,set-up | tt-project/harness/bin/fasth3-reconcile`.
   A failed job: quote the last 20 lines of `batch/run.last.log` and its first error line.
2. Judge: clip seconds 3 < 2 < 0; the three log lines; arm 3's first timed clip at 0 programs, 0 captures.
3. `git fetch origin ltx-rt`. If the tip moved (#998 removes the HyperFlow 6 s row of the same table): rebase, rerun
   the named host tests and `ttp checks --target origin/ltx-rt`, rerun the lean check on the new head. The device
   job stands when the conflict is only on neighbouring table or test-list lines.
4. `ttp push --detach`; hand off waiting with its printed `retry_when`, `next_step` "report the push",
   `retry_after_s` 900, no `wake_tier`.
5. After the landing: `bash tt-project/t1001/after-land.sh f278279b4dc37fc3101c023f9013ce9d66baf0af <job id>`
   (landed note, note to sulphur from `sulphur-note.txt`, gap-table row; safe to run twice). The gap-table row
   `low-res` is replaced in place, so it gets the whole low-res saving of this job (off minus first 3), not only the
   part against the first 2 (t985 had put 1.69 s there: off minus first 2). Say both numbers in the hand-off.
6. Final `result.json`: `message` (chat reply: sha on ltx-rt and its PST time, clip seconds with 0, 2 and 3 low-res
   forwards, gap left to 3.7 s, what sulphur was told), `cells: ["lowres-v1t-10s-4-first3"]`, `self_check`.

## State at 18:40 PST 11-28 (run 3576)

- blx04 broker job 242 (18:19-18:31 PST) passed on f278279b4dc3: 5.47 s first 3 (5.46-5.49), 6.73 s first 2,
  8.34 s off; 3 steady clips an arm, one load, no export, host load 41-56. The three log lines are as expected; arm 3's
  timed clips added 0 programs and 0 captures (its untimed clip, the request warm-up ends with, added 17).
  Split table: `python3 tt-project/t1001/fasth3_ab.py table /home/smarton/fasth3/data/t1001/out/f278279b4dc3/results.jsonl`;
  `--reconcile 2 3 forwards,set-up | fasth3-reconcile` exits 0.
- ltx-rt had moved (7af11e9b34e, 73929e4fc67: #998 took the HyperFlow 6 s row out). Rebased: head
  `8c48287586b55e33e8bae2ebd4cd5f83cb8493fd` (+11/-10). The conflict was only the neighbouring table row and test-list
  line, so job 242 stands. On the rebased head: 34 host tests pass (the new case fails on the base pipeline: 1 failed,
  2 passed), `ttp checks --target origin/ltx-rt` 4 checks passed (run 3576), lean-code check pass (run 3576 `ponytail.json`).
- Landed: `ttp push` put `8c48287586b55e33e8bae2ebd4cd5f83cb8493fd` on origin/ltx-rt at 18:37 PST 11-28
  (marker `tt-project/state/pushes/t1001-20261129-023538-3436135.json`, status pushed).
- `after-land.sh` ran (18:39 PST): landed note filed, note to sulphur f81bd110f16958f8 (1542 characters), gap-table row
  `low-res` 2.87 s (off minus first 3; 1.26 s of it is this task's step from first 2), tp-commit ec245c0d6c3.
  The gap-table tool's own "gap left 4.43 s" counts from the 8-forward 13.15 s row; this cell's measured clip is
  5.47 s, 1.77 s over 3.7 s.
- Nothing left but the hand-off. Not in serving until sulphur deploys it.
