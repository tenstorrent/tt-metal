# t871 notes (worker hand-off state)

Branch `ttp/t871-land-main-s-66705-faster-pooled-entry-bi` on origin/ltx-rt tip 98bac7b10f3:
- 3ddf0a0443e = `git cherry-pick -x 72f1222b6c4` (main's #66705, faster pooled-entry bias)
- ee405fbbaf9 = the row-max cut + `test_row_max_growth[pooled|kept_only]` + its CI_SUBSET entry

Done: local CPU build clean (`tt-project/t871/build871.sh`, exit 0 at 16:40 PST 11-27, 1685 steps; log
`tt-project/state/runs/3232/build871.log`); opus review: no blocking finding (two nits, see the hand-off).

## Exabox: one run on bh-glx-120-a07u02 (coordinator update 16:37 PST 11-27)

Run `t871-all-1128T004701`, submitted 16:47 PST 11-27 (`tt-project/state/runs/3232/sub871c.log`):
build job 242219 (CPU only), then up to 3 device jobs x 30 min of `exa871all.sh` (expected 2).
- job 1: `exa871.sh` units t1 (op ms a call for rt, c1, c2: cases sparse:sol:s5l24 and dense) and growth
  (test_row_max_growth on c1 and c2, outputs saved); then `exa871clip.sh` compiles the after arm's kernels.
- job 2: the 10 s Sol clip (243 frames, 1344x768, 9 steps, seed 0) before / after / before2, 4 timed clips a
  block; then, only in the time left, growth on the mutants nors, nor2 and the 15 nightly ids on c2.
Earlier: run `t871-op-1128T003315` cancelled before anything ran (its build job 242205 was pending for a06u08,
which is inside another user's job); a second submit was refused at sync (rc 5), nothing queued.

Moved 17:05 PST 11-27 (coordinator update 16:55 PST): a07u02 went into another user's job 242183 (10 h 35 min left at
17:03 PST), so run `t871-all-1128T004701` was cancelled before anything ran (build job 242219 never started; `submit.sh
move` would not move it: it counts only our own jobs ahead). Same command resubmitted with `--node bh-glx-120-a06u08`
(only our jobs there: 242186 running, 242262 and 242130 pending): run **`t871-all-1128T010637`**, build job 242267
queued 17:06 PST (`tt-project/state/runs/3256/sub871d.log`). Likely end about 19:30 PST, at the latest 20:30 PST.

Probe: `tt-project/t871/wait871.sh` (0 = run over, 1 = still going, 255 = connection down).

## Next step

1. `tt-project/exabox/submit.sh fetch t871-all-1128T010637` -> `/home/smarton/fasth3/data/exabox/t871-all-1128T010637`.
2. Read `run.log`, `exa871all.log`, `exa871.log`, `exa871clip.log`, `job-*.rc`; note each Slurm job (id, node, start,
   end in PST, purpose).
3. Op rows: `out_<arm>_1/results.jsonl` (`op_ms` of `9600/sparse:sol:s5l24` and `9600/dense`) beside #840's
   13.21 / 11.78 / 11.61 ms (measured on a06u08, another node) with `fasth3-reconcile bucket`.
4. Growth: `growth/growth.jsonl`: c1 and c2 md5 equal per id; `pcc_ref` against the test's 0.995 floor.
5. Clip: `timed.j<job>/<before|after|before2>/batch-rows.jsonl` (median ms_per_step, wall_s), mp4 md5 before vs
   after; reconcile (rt - c2 ms a call) x 48 x steady steps against the clip change; gap to 1217 ms and 3.7 s.
6. If the row-max cut needs work: hand off commit 1 only (ee405fbbaf9 on a side ref, `continue:` follow-up).
7. `ttp checks --target origin/ltx-rt` result, `tp-commit --check`, hand-off with the table as `message`.

Keep the worktree free of untracked files while exabox runs use tree t871 (submit.sh sends them as a patch).

## 18:10 PST 11-27 (run 3285)
- Exabox run t871-all-1128T010637 cancelled (all three nodes inside other users' jobs); no device job of this task ever started.
- Branch rebased on origin/ltx-rt d7b4928b5ca and split: head b3470869ad5 = main's #66705 only (express landing); row-max cut 5911b3c5ec6 kept on side ref ttp/t871-rowmax-cut (its test_row_max_growth has never run on a device).
- Left (continue follow-up): blx04 broker jobs for the growth test, op ms a call rt / +66705 / +row-max, 10 s Sol clip before/after; then commit 2 to review.
