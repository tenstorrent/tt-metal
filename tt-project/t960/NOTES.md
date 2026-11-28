# t960 NOTES: state at 06:20 PST 2026-11-28 (run 3450). Read this section first, then "Next wake" below.

- Job 081 (chain960b, head 61f60ce8cfd) failed on my test driver, not the product: `drive_t960.py:113` read
  `run_blocks._tracers_keyed`; since the step cache landing the traced method is `block_stack` (AttributeError after the
  51 s model load, before any clip). Fixed in `drive_t960.py` (`_traces`).
- ltx-rt moved to 2ce21e3fcac (#966's r2v prompt-window fix, 3 Python files, none of mine). Rebased clean:
  Mystic **6a722c89c076** (C1), 10 s default **b8c2bb486491** (C2, the worktree's head). Host test file: 48 passed.
- Lean check of b8c2bb486491: pass, no findings (opus subagent; `state/runs/3450/ponytail.json`, record
  `ponytail-b8c2bb486491.json` here). A new head needs a new skill run: never copy a verdict to another head.
- Running, detached from run 3450: `chain960c` (`NO900=1 NO_DEFAULT=1`, 600 s jobs, plan one then one2) and
  `finish960c` (`finish960.sh`; log `state/runs/3450/finish960c.log`, rc `finish960c.rc`). Read "Next wake" below with
  chain960c for chain960b and finish960c for finish960b. Job 081's records: `data/t960/out/one-081-61f60ce8cfd1`.
- Disk: the submit was refused at 06:10 PST (`fasth3/data` 816 G, limit 800). Deleted `data/t648/jit` (25 G, kernel cache
  of finished #648, last written 11-13). #972's folder holds 112 G: if the guard refuses again, the chain keeps
  retrying (160 tries, about 3.5 h); free more (`data/t809/jit` 29 G is #809's, ended) rather than wait.
- For the final hand-off, beside the template below: device jobs per head: 081 on 61f60ce8cfd (driver fault, no clip);
  the chain960c jobs on b8c2bb486491 on 2ce21e3fcac. Not proven: the no-switch t2va path was not rerun after the
  rebases (job 077 ran on 3480d64c258; the host tests cover the schedule choice); served-export loudness is from job
  018 on the old base; F3 itself (sulphur builds and deploys it).

# (older) t960 NOTES: state at 05:50 PST 2026-11-28 (run 3441). Read this section first; older sections below are history.

## Where it stands
- ltx-rt tip f978620f6b3. The commits were rebased on it: Mystic **54c5167f8d5d** (C1), 10 s default **61f60ce8cfd1** (C2,
  the worktree's head, branch `t960-default10-keep` too). Old heads (the passed device jobs 068 and 077 ran on them):
  78f0336f95a and 3480d64c258, on 372c0cd84cd.
- Rebase: HyperFlow's landing (c33580b7301) edited `_requested_sol_schedule` and `_sol_preset`, which C1 edits. Resolved to
  my side, plus a 2-line guard in the Turbo `_sol_preset` so adapters on ref2va keep the tip's behaviour. By the 05:00 PST
  rule this means the 12-shape job reruns on the rebased head: chain960b (`NO900=1 NO_DEFAULT=1`, 600 s jobs only),
  first job 081. Job 077 (plan default, t2va) is not rerun: the landings under it changed only preset-table lines and
  test lists for C2, and the rerun covers the stacked head.
- On both rebased heads: host test file passes, lean check passes with no findings (`ponytail-54c5167f8d5d.json`,
  `ponytail-61f60ce8cfd1.json` here), `ttp checks --target origin/ltx-rt` passed on C1 and was started on C2
  (`state/runs/3441/checks.out`).
- No gap row: `harness/bin/fasth3-rows-owners.json` has no row for the 10 s default (only `10pct-kept`), so
  `fasth3-gap-row` was not run.

## What runs (detached from run 3441)
- `chain960b`: the rerun. Markers `chain960b.one.end` (ok/failed), `chain960b.done`, `chain960b.results`, `.state`, `.log`.
  Results `/home/smarton/fasth3/data/t960/out/one/results.jsonl` (+ `out/one2/` when the first job served 12 of 24).
- `finish960b` (`finish960.sh`, log `state/runs/3441/finish960b.log`, rc `finish960b.rc`): waits for the chain, judges with
  `judge960.py` (24 cells, 0 programs, 0 traces, full frames, free L1 not under its warm-up level, forwards ddds /
  dddsssss), then pushes the stacked head once (both commits land in order), and posts with `NOPUSH=1 land960.sh`:
  `landed:` notes, the replies to sulphur (1a566cbbf48a9464 Mystic, 6033d41d5d68cef7 default + numbers), o180/o177/o188
  progress. If ltx-rt moved it goes on only when every commit under is `minimax_h3:` Python, `bodies960.py` says the
  edited functions are unchanged, the commits cherry-pick clean and the host test passes there; else exit 5.

## Next wake: read `finish960b.rc`
- **0**: both landed and posted. Shas in `land960-mystic.sha`, `land960-default10.sha`; numbers in `finish960.judge`,
  full table `finish960.table`; note ids in `finish960b.log`. Write the final hand-off (`done`, outcome landed) from the
  template below, commit NOTES.md with tp-commit.
- **3**: the rerun did not pass. Nothing pushed. Quote the failed job's last 20 log lines and first error line
  (job ids in `chain960b.state`), then fix or hand off `failed`/a follow-up. If it only ran out of the 600 s
  (`out/one/stopped`), split the plan further; never 900 s again, never 1200.
- **4**: checks or the push did not land: read the log tail; push by hand from the worktree (`ttp push --detach`, add
  `--land` if asked), then `NOPUSH=1 bash tt-project/t960/land960.sh mystic "<jobs>"` and `... default10 "<jobs>"
  tt-project/t960/finish960.numbers`.
- **5**: ltx-rt moved and a model must judge: rebase C1, C2 on the tip, host test, lean check on the new heads (skill
  tt-ponytail-review, opus subagent), checks; rerun the 12-shape job only if a function body these commits edit changed.
- The task's budget is nearly spent (about $4 left of $50 after run 3441): keep the wake short.

## Final hand-off template (fill the shas and the rerun's numbers)
- cells: mystic_commit_landed, default10_landed, shapes12_one_process, sulphur_notes.
- conclusion: all 12 shapes (t2v/i2v/r2v at 4, 6, 10, 15 s) run Sol in place in one worker process at 4 and 8 steps
  with no compile, no trace capture and no L1 growth on served requests, on the Mystic commit and the 10 s default
  commit (ref2va pipeline, `H3_SOL_ATTN=1`); with no switch a t2va pipeline runs Sol up to 10 s and dense at 15 s.
- heads per device job: 068 (12 shapes, 900 s once) and 077 (default) on 3480d64c258 on 372c0cd84cd; 060 ran out of
  its 600 s in warm-up on the same head; the chain960b jobs on 61f60ce8cfd on f978620f6b3.
- beyond the titles: `sol_schedule(..., default_on=)`; the default applies only on a t2va pipeline; ref2va gets the
  10Eros-Max preset only with `H3_SOL_ATTN=1` (every length); adapters (HyperFlow, LightX2V) on ref2va unchanged;
  two host cases (an `H3_SOL_TAU` row; a second request with the same schedule and a new prompt length keeps traces).
- reconcile (job 068, 10 s t2v at 8 steps): render 14.67 s = encode 0.26 + 8 forwards 12.71 (3 dense, 5 sparse) +
  other sections 1.91, residue -0.21 s (sections inside the encode are in both).
- gap: 10 s clip against 3.7 s: in the one worker 9.6 s at 4 steps (gap 5.9 s) and 14.7 s at 8 steps (gap 11.0 s) on job
  068; with the default on a t2va pipeline 8.4 s and 13.4 s (job 077). These commits add no new cut: they turn the
  measured Sol preset on (933: about 2.3 s against dense on the 10 s text clip). Open cuts per 10 s clip at 8 forwards
  (`t879/GAP.md`): 4 forwards instead of 8 5.7 s; low-res first steps 1.4-3.0 s; non-attention matmuls 1.2-1.4 s; 10%
  kept 1.0 s (all from the table, not re-measured here). Gap left there: 0.7-1.0 s at 4 forwards at best, 3.4-4.6 s at 8.
- step 5a: `warmup()` captures the dense and the sparse trace at every length; served clips up to 10 s replay both, over
  10 s only the dense one unless `H3_SOL_ATTN=1`.
- loudness: served export, 10 s default minus dense, 4 Mystic pairs: +0.10, +0.20, -0.80, +0.60 LU (mean +0.02).
- self_check: the lean check found nothing on either rebased head.
- not proven: sulphur's own server path (its `warmup()` call and settings); look and sound of 15 s Sol clips (opt-in
  only); HyperFlow/LightX2V on ref2va on a device (behaviour unchanged from the tip).
- context_gaps: sulphur's two notes and its release tree could not be read; the spec did not say the default is off on
  ref2va; the 05:00 rule did not foresee HyperFlow's landing editing the same function bodies.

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
