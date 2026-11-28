# t960 notes (read first on every wake)

All times PST. Tools by absolute path: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp` (`$T`).
Worktree `tt-project/worktrees/t960`, branch `ttp/t960-land-mystic-s-sol-preset-and-the-10-s-so`.

## State at 04:25 PST 11-28 (run 3425)

- Base: origin/ltx-rt 372c0cd84cd (the Sol L1 fix).
- Commit 1 (Mystic): `78f0336f95a197be042d70db3ca2af9c73a0b44c`: the task branch is AT THIS COMMIT now, so the
  first push lands it alone.
- Commit 2 (10 s default): `3480d64c2580669bf92f63108fba78c955ef7a1f`, kept on local branch `t960-default10-keep`
  (child of commit 1). Stacked diff against ltx-rt: 3 files, +42/-21 (no `why this size:` line needed).
- Host tests on 3480d64c258: `test_sol_schedule_minimax_h3.py` 39 passed (12.2 s). The head's test file on base
  78f0336f95a: 4 failed, 35 passed (the 3 `_EROS_DEFAULT` rows of
  `test_the_10eros_max_turbo_file_runs_sol_attn_by_default` and `test_the_default_runs_a_clip_over_its_length_dense[env1-False-243-dense1]`);
  `test_a_new_prompt_length_keeps_the_denoise_traces` passes on base too (it pins existing behaviour).
  Runner: `/tmp/t960-hosttest.sh <tree> <test file>` (t889's built ttnn on PYTHONPATH; may be gone after a reboot).
- Lean-code check: pass, no findings, both heads: `tt-project/t960/ponytail-78f0336f95a1.json`,
  `ponytail-3480d64c2580.json`. Before a push copy the one of the exact head to `$TTP_RUN_DIR/ponytail.json`
  (a new run has a new run dir). If a rebase changed the sha with the same patch (`git range-diff` empty), write the
  new head into a copy and say so.
- `ttp checks --target origin/ltx-rt --detach` of 78f0336f95a started in run 3425 (it waited for a test slot):
  `$T checks --result tt-project/state/runs/3425` (exit 0 once ended), result in that folder's checks.rc / checks.out.
- Device: `chain960.sh a 3480d64c258...` detached in run 3425 (`state/runs/3425/chain960.log`, `.rc`). It tests the
  STACKED head (tree snapshot `/home/smarton/fasth3/data/t960/tree-3480d64c2580`, binaries of worktree t889).
  Files: `tt-project/t960/chain960a.results` (a line per job), `chain960a.one.end` (ok/failed once the one-process
  stage ended), `chain960a.done` (rc once all ended), `chain960a.state`/`.log` (chainlib), `spec-*.txt`.
  - plan `one` (job 060 first): ref2va pipeline, `H3_SOL_ATTN=1`, Mystic: 12 warm gens (4 forwards each), then round 1
    (every shape once, 8 and 4 steps alternating), then round 2 (the other step count). 600 s. If 600 s ended it:
    `one2` (rounds swapped) when round 1 was complete, else `one` once at 900 s (spec id t960-one-900; say so).
  - plan `default`: t2va pipeline, no switch: the 10 s default's device test (8 warm, 16 served: text and image at
    4, 6, 10, 15 s, 4 and 8 steps; 15 s must run dense: `dense` = dddd/dddddddd, others ddds/dddsssss).
  Output: `/home/smarton/fasth3/data/t960/out/<plan>/results.jsonl` (+ `done` or `stopped`), job log
  `out/<plan>/batch/run.last.log`. Table and cells: `python3 -I tt-project/t960/table960.py <results.jsonl> ...`.
- Loudness (step 2, done): served export, 10 s default minus dense on job 018's 4 pairs (Mystic, same job, kind,
  seed): 10t s0 +0.10, 10t s1 +0.20, 10i s0 -0.80, 10i s1 +0.60 LU; mean +0.02 LU
  (`/home/smarton/fasth3/data/t960/audio/loud960.json`, `tt-project/t960/loud960.py`). Does not hold the landing.
- Ledger: blx04 change #6554 (data folder `/home/smarton/fasth3/data/t960`, ends 12-05).
- Obligations o177, o180, o188: progress recorded 03:58 and 04:22. o177/o180 due 05:15; then every 2 h. Receipts
  only once landed and checked.

## Judging (express rule: only a served clip that is wrong, crashes or captures a trace at request time blocks)

Plan `one` passes (Mystic's cells, and `shapes12_one_process`) when: job exit 0; every served request has
programs added 0, traces added 0, full frames (107/158/243/362), no error; `dense` is `ddds` (4 steps) and
`dddsssss` (8 steps) at every length incl. 15 s; the job log has "attention: Sol-Attn (tau 1.13, dense steps 3"
(preset from the Mystic file name); free L1 does not fall from request to request after the warm gens (0-384 B per
NEW Sol shape during warm-up is the known cost of the fix, job 046). Plan `default` passes the same way, with 15 s dense.

## Next steps

1. `one` passed: `cp tt-project/t960/ponytail-78f0336f95a1.json $TTP_RUN_DIR/ponytail.json`, check the checks
   result, then (worktree at 78f0336f95a)
   `$T detach land960-mystic --idle-ok "waits on the push queue and its checks" -- bash tt-project/t960/land960.sh mystic "blx04 job <ids>"`.
   It pushes (`ttp push --detach`), and the minute the commit is on ltx-rt posts `landed:`, the reply to sulphur's
   note 1a566cbbf48a9464 and o180/o188 progress. Sha in `tt-project/t960/land960-mystic.sha`; note ids in its log.
2. `default` passed and commit 1 landed: in the worktree `git fetch origin ltx-rt`, `git rebase origin/ltx-rt`
   is not needed when the branch IS on ltx-rt: `git merge --ff-only t960-default10-keep` if commit 1 landed with
   its sha unchanged, else `git cherry-pick 3480d64c258` onto the landed tip (SKIP=check-models-do-not-import-tests).
   Ponytail json of the exact head to `$TTP_RUN_DIR/ponytail.json`, `$T checks --target origin/ltx-rt`, then
   `land960.sh default10 "blx04 jobs <ids>" <numbers file>`: the numbers file is the per-shape text for sulphur
   (warm s, clip s at 4 and 8 steps, free L1, programs added; under about 2,500 characters), reply to 6033d41d5d68cef7.
3. After both: `tt-project/harness/bin/fasth3-gap-row` for the 10 s default's row (see `bin/fasth3-rows-owners.json`;
   933's figure: about 2.3 s saved on the 10 s text clip against dense; use this job's 10t8 against dense if measured,
   else say estimated), receipts o180/o177/o188, tp-commit new files, `tp-commit --check`, result.json.

## Facts for the hand-off

- What the heads hold beyond the titles: `EROS_MAX_TURBO_STEMS = ("v1t", "v1tm")`; `sol_schedule(..., default_on=)`;
  the default applies only on a `t2va` pipeline; a `ref2va` pipeline (one worker for text, image and reference jobs)
  gets the preset only with `H3_SOL_ATTN=1` (then at every length); `SOL_DEFAULT_ON = {"10eros-max": 243 frames}`;
  off switch `H3_SOL_ATTN=0`; two host cases (an `H3_SOL_TAU` row, the prompt-length test).
- Step 5a: `warmup()` runs every rung with step 0 dense and step 1 sparse, so both traces are captured at every
  length. Served clips up to 10 s replay both. Clips over 10 s run dense by default and replay only the dense
  trace: the sparse trace of the rungs over 10 s is captured but not replayed unless `H3_SOL_ATTN=1`.
- Not proven by this task: sulphur's own server path (`warmup()` call, its settings: the release tree is not
  readable); VBench/listening of 15 s Sol clips (Sol at 15 s is opt-in only); the 12 shapes with the server's audio
  trace settings other than the driver's.
- context_gaps: sulphur's notes 1a566cbbf48a9464 and 6033d41d5d68cef7 and its release tree could not be read; the
  spec did not say that the default is off on ref2va, so the one-worker job runs with `H3_SOL_ATTN=1` and the
  default got its own t2va job.
- reconcile/gap lines: from table960.py (render = encode + forwards + sections + residue); gap table
  `tt-project/t879/GAP.md`, target 3.73 s for the 10 s clip.
