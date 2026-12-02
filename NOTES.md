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
- Next: read the results (job id from r.state; `tt-device-mcp status -j <id>`), `ttp note` the job id, send the one
  note to sulphur (result of the run; the commit is tests and comments only; ends `[Authored by AI]`),
  `ttp obligation receipt o439`, remove /tmp/t1165-pony.t6tYsJ, `tp-commit --check`, result.json (with `message`,
  `cells`, `self_check`, the 8-against-4-forwards gap in `context_gaps`, the follow-up on
  pipeline_minimax_h3.py:860 still saying Turbo). A failed job: its first error line and last 20 log lines; a chain
  that ended with every submit refused is relaunched as it is.
