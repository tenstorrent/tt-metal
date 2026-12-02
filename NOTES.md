# Task #1165 notes

- Device job (part 1): chain `tt-project/t1165/chain1165.sh`, launched 12:10 PST 12-02 with `ttp detach chain1165`
  (run 4246: `tt-project/state/runs/4246/chain1165.{log,rc}`); state `tt-project/t1165/r.state`, log `r.log`,
  end marker `r.done` (the chain's exit code). One job: `spec-r.txt` = `run1165.sh 570 ex2-f8-s42 ex2-f4-s42`
  (v1t ref2va, 1344x768, 10 s, no switch set, tree 4e1ea29b1714, build worktrees/t1140-land).
  FastH3's blx04 submits are held until about 14:00 PST 12-02 (exit 75, the chain retries every 300 s, 40 tries).
- Results: `/home/smarton/fasth3/data/t1165/out/` (`setup.jsonl` block 0's settings, `v1t-ex2-f8-s42.json` and the
  optional `v1t-ex2-f4-s42.json`: pattern_ran, step_s; `run.log`). Machine change #6985 (data folder, ends 12-09).
- Finding before the run: `SOL_DEFAULT_ON_REF[EROS_MAX_V1_TURBO]` has only `("reference", 4)`, so the 8-forward
  reference job runs dense by the table; the optional 4-forward clip shows the entry's sparse forwards.
- Part 2 is landed (12:32 PST 12-02): ltx-rt = 9f36011a7d297833c50ad22071599a11a99c4ca3 (tests and comments only; land
  branch `ttp/t1165-erosmax-low-step-file-s-four-off-default-land`). `ttp checks --target origin/ltx-rt` passed on it
  (run 4246 `checks.log`; the rerun of the added tests was skipped: the push checks collect none of them, task #968's
  part), the ponytail lane passed on it (run 4246 `ponytail.json`), the landed note is posted. Test ids (tip build,
  `TT_METAL_HOME=$B PYTHONPATH=$PWD:$B/ttnn:$B/tools`, B = worktrees/t1140-land):
  `models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py::test_a_pruned_checkpoint_without_its_speed_defaults_runs_like_a_full_one`
  and `::test_the_transformer_hands_pruned_speed_defaults_to_its_blocks`: 2 passed on the head, 2 passed on the base
  4e1ea29b1714 too (they cover behaviour the base has); with the hand-over line or the FF up flag read removed
  in a scratch copy each fails. Commits of models/ files used `SKIP=check-models-do-not-import-tests` (the hook
  fails on the untouched LTX file models/tt_dit/tools/diffvae_bench.py:756, as on ltx-rt).
- The device job runs the tree 4e1ea29b1714 (ltx-rt before this task's commit, which changes no code that runs).
- Obligation o439: progress recorded 12:13 and 12:30 PST; the receipt waits for the device run.
- Part 1 done (15:51 PST 12-02): blx04 broker job 275, exit 0, 214.7 s (submitted 14:37 PST after 29 refused tries,
  the hold and then task #1151's turn). v1t reference job, 1344x768, 10 s, seed 42, case ex2, no switch set:
  block 0 has no all-gather pins (FF up, to_qkv) and HiFi2 on to_qkv, FF up and ring attention (no override);
  8 forwards `dddddddd` (step_s 29.989 with compile, then 2.27-2.30), 4 forwards `ddds` (2.775, 2.29, 2.294, then
  7.609 for the sparse forward with its first compile: no steady sparse time). Luma 107.7 +- 55.0 and 105.2 +- 53.0.
  No mp4 was written: the driver reads the frames only.
- Why 8 forwards run dense: `SOL_DEFAULT_ON_REF[EROS_MAX_V1_TURBO]` lists `("reference", 4)` only. sulphur's
  h3-10eros-max-r2v default is 6 forwards (ltx_server/h3.py:209), so it runs dense too.
- Note to sulphur: 9fc201238e742ace. Receipts for this task's part filed on o439 and o423.
- Nothing left. Two older comments still say Turbo for the low-step ErosMax file (pipeline_minimax_h3.py:857-859,
  policy.py above the `EROS_MAX_V1_TURBO` reference entry); no follow-up filed, it changes nothing that runs.
