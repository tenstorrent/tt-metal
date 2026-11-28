# t966 notes (fix of review #947 on #906: ref2va set-up, 64 fixed prompt windows)

Times PST, 2026-11-28. The task lands its fix itself (Update 04:20 PST; re-review 967 reviews the landed commit).
Order o176 (user msg 1371) and sulphur's note 5c02ed0a36330795 wait for the commit.

## State at the end of run 3433 (05:00 PST)

- Worktree `tt-project/worktrees/t966`, branch `ttp/t966-h3-ref2va-set-up-cut-the-token-refiner-s`, head
  **1b3710e85df7466ebfa88b9745017fd4e2b1d218**, 7 commits on origin/ltx-rt bc3430de84e (3 files, +51/-3). Finding 1 is
  fixed (the short-padding branch of `prompt_window_bounds` is gone; the test bounds every piece). Finding 2 (push
  checks run no H3 unit test) is a harness task, not ours.
- Unit tests (9) pass on the head:
  `C=/home/smarton/fasth3/tt-metal/tt-project/harness/checks; ttp clip -- env FASTH3_TREE_COMPARISON="$PWD/ttnn/ttnn/comparison.py" PYTHONPATH="$C:$C/subproc" /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest -q -p no:cacheprovider --noconftest -p fasth3_ltx_unit_fixtures models/tt_dit/tests/unit/test_minimax_h3_prompt_windows.py`
- `ttp checks --target origin/ltx-rt`: passed 5 of 5 on the head (run 3433 `checks.out`).
- Lean-code check (opus): pass, no findings, on the exact head: `tt-project/t966/ponytail-1b3710e85df7.json`. Before a
  push copy it to `$TTP_RUN_DIR/ponytail.json` (a new run has a new run dir). After a rebase with an empty
  `git range-diff` write the new head into a copy and say so; else rerun the lane.
- Commits and rebases need `SKIP=check-models-do-not-import-tests` (the hook fails on a line already on ltx-rt,
  `models/tt_dit/tools/diffvae_bench.py:756`).
- Data folder `/home/smarton/fasth3/data/t966` (ledger entry #6556): `tree-1b3710e85df7` (snapshot of the head),
  `jit` (kernel cache, a copy of #960's), `out` (the job's output), `land` (the landing's files).

## The one device job (Update step 6)

`chain966.sh 1b3710e85df7` was launched detached in run 3433 at 04:55 PST (`state/runs/3433/chain966.log`, `.rc`;
the chain's own log `tt-project/t966/chain966.log`, results `chain966.results`, end marker **`chain966.done`**: 0 ok,
1 failed, 99 device fault). It submits `run966.sh` through `blx04-submit.sh` (box health, occupancy, device-lint,
the locked-run wrapper, `--preemptable`, 600 s), at most 3 jobs (again only after a preempt or exit 7 = a length left).
At 04:58 PST it waited behind jobs 067-069 (rank 1 in `state/fasth3-blx04-waiting.json`).

The job (`drive_t966.py`): 10Eros-Max ref2va as sulphur serves it, one model load, 4 forwards, 1344x768, 158 then 243
frames. Per length two arms as blocks: `new` (the head's 64 windows; warm, 3 timed clips of prompt A, 1 of prompt B) and
`old` (the padding as one window, what ltx-rt has: the control; warm, 2 timed, 1 of B). Records
`/home/smarton/fasth3/data/t966/out/P_158.json`, `P_243.json`, `complete`, log `out/run.<n>.log`.

Read it: `python3 -I tt-project/t966/read966.py` (last line `verdict: land`, exit 0, or `verdict: do not land: <why>`).
It lands when: both lengths finished; the new arm's timed clips built 0 programs; video shape `[frames, 1152, 1344]`;
old and new outputs identical per prompt; the new set-up is lower. It also prints whether the outputs equal #906's
clips (job 003, an older base): a difference there alone does not block (ltx-rt moved since: low-res default, Sol
presets, step cache), report it with the reason. The new arm's prompt B clip at 243 frames may build about 17 programs:
in #906 the first prompt B clip at 243 did (the denoiser's packed-sequence bucket the warm clip did not cover); that
is the warm-up answer for sulphur, not a failure.

A failed job: quote the last 20 lines of `out/run.<n>.log` (or the broker log
`/var/log/tt-device-broker/*_<id>.log`) and its first error line before naming a cause. Exit 3 = a guard of
run966.sh (`[t966] ...`). A preempted job is resubmitted by the chain; relaunch the chain unchanged if it died
(`ttp detach chain966 --idle-ok "waits on the blx04 broker" -- bash tt-project/t966/chain966.sh 1b3710e85df7`).

#906's numbers for comparison (job 003): set-up 0.917 -> 0.391 s at 6 s, 0.885 -> 0.366 s at 10 s; clip wall
6.65 -> 6.13 s and 10.19 -> 9.65 s; at 10 s new: set-up 0.37 + 4 x 1.832 + rest 1.95 = 9.65 s.

## Run 3443 (05:22-05:45 PST): job 075, the driver fix, the rebase, the detached landing

- Job 075 (05:18-05:21 PST, head 1b3710e85df7) ran the 6 s length in full: set-up 0.931 -> 0.422 s, outputs identical
  old against new and equal to #906's clips, 0 programs on every clip. It then failed before the 10 s length on the
  driver, not the model code: first error line `AttributeError: 'MiniMaxH3Transformer3DModel' object has no attribute
  'token_refiner'` (drive_t966.py:146): the timer stand-in's clean-up removed the instance's own `token_refiner`.
  Fixed (the original is put back; tt-project 784c50b2803). `P_158.json` is kept; the next job runs only 243 frames.
- The chain was relaunched in run 3443 with first try 2 (`chain966.sh 1b3710e85df7 2`; `state/runs/3443/chain966.rc`).
- origin/ltx-rt moved to f978620f6b3 (three Sol default commits: HyperFlow, LightX2V up to 6 s, LightX2V up to 10 s;
  pipelines/minimax_h3 and its Sol test only). The branch is rebased: head **2ce21e3fcac802d79421c552058131c8c7705fbc**,
  `git range-diff` all `=`, the three changed files equal 1b3710e85df7's. Under the coordinator's 05:00 PST rule the
  device job on 1b3710e85df7 stands. 9 unit tests pass on the new head; `ttp checks --target origin/ltx-rt --detach`
  runs in run 3443. Lean verdict: `ponytail-2ce21e3fcac8.json` (the pass of 1b3710e85df7 with the new head written
  in: same patch).
- `finish966.sh`, detached in run 3443 (`state/runs/3443/finish966.log`, `.rc`): waits for the chain and the checks,
  then runs `land966.sh` (push, landed note, reply to sulphur, gap row, o176 receipt). Exit 0 landed; 3 not ready;
  4 the push did not land; 5 the chain failed; 6 the checks failed; 8 landed, a note step failed.
- The wake: read `state/runs/3443/finish966.log` whole, then `/home/smarton/fasth3/data/t966/land/` (`landed.sha`,
  `landed.when`, `read966.out`, `sent.*`) and write the final hand-off (step 5 below). On 3/5/6 fix and rerun by hand
  (a new run needs its own `ponytail.json` and checks); on 4 hand off with the push's text in full.

## Next steps (the wake)

1. `cat tt-project/t966/chain966.results; python3 -I tt-project/t966/read966.py`. Not `land`: read the log, fix or
   hand off with the evidence.
2. In the worktree: `git fetch origin ltx-rt`. If origin/ltx-rt is still bc3430de84e: nothing to do. If it moved
   (#960 was landing two Sol default commits): `SKIP=check-models-do-not-import-tests git rebase origin/ltx-rt`,
   `git range-diff bc3430de84e..1b3710e85df7 origin/ltx-rt..HEAD` (empty = same patch), rerun the unit tests, look
   whether the new ltx-rt commits touch the ref2va path (`git diff --stat bc3430de84e origin/ltx-rt`); a new device
   job only if they change what a ref2va request runs with no switch set (then `prep966.sh <new head>` and the chain
   with the new sha12, after removing `chain966.state` and `out/`). `ttp checks --target origin/ltx-rt` on the new head.
3. `cp tt-project/t966/ponytail-1b3710e85df7.json $TTP_RUN_DIR/ponytail.json` (with the new head written in after an
   empty range-diff).
4. `ttp detach land966 --idle-ok "waits on the push queue and its checks" -- bash tt-project/t966/land966.sh "blx04 job <id>"`.
   It checks the verdict and that the head's files are the device-tested ones, runs `ttp push --detach` (never a raw
   git push), and the minute the commit is on ltx-rt posts `landed: <sha> ref2va set-up fix`, the reply to
   5c02ed0a36330795, the gap row (`fasth3-gap-row ref2va-setup <saved at 10 s> <sha> 966`) and the o176 receipt
   (milestone ref2va-setup). Files: `/home/smarton/fasth3/data/t966/land/` (`landed.sha`, `landed.when`, `sent.*`,
   `read966.out`). Exit 4: the push did not land; hand off with its text in full (re-review 967 lands it).
5. Hand-off `done` with: cells r2v-6s-4f and r2v-10s-4f; the commit on ltx-rt with its push time in PST; set-up
   before and after at 6 s and 10 s; outputs equal or not (old against new, and against #906's clips); the reconcile
   line (set-up + 4 x step + rest = clip wall; the reader prints it); the gap line (10 s clip time against 3.7 s);
   not run on a device: a ref2va prompt over 57,344 rows (short padding, empty windows; covered by the unit tests
   and the kernel's windowed-attention tests only). Say that the pre-commit hook was skipped for the line already on
   ltx-rt, and name ledger entry #6556. No PR.
6. o176: `ttp obligation progress o176 "<evidence>"` at least every 2 h (last: 04:35 PST).
