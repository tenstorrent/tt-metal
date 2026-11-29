# t998 notes (HyperFlow 6 s low-res default out of ltx-rt)

State at 17:26 PST 11-28 (run 3563):
- Code: branch `ttp/t998-take-the-low-res-first-steps-default-for` in `tt-project/worktrees/t998`, one commit
  `deda19f1dca62170c633fa7e63a64869662cbff8` on origin/ltx-rt tip 82a371afa76 (+4/-5 lines, 2 files): the row
  `(HYPERFLOW_V1, 47, 48, 84, 8)` is out of `LOWRES_DEFAULTS`; the test moves that cell to the full-resolution list;
  the table comment names background stability as part of the bar (the lean-code review's one finding, fixed).
- Tests: `test_lowres_steps_minimax_h3.py` 34 passed on the head (run as h3-host-tests.sh does). On the base pipeline
  with the new test: 1 failed, 33 passed
  (`test_other_requests_stay_at_full_resolution_by_default[9297f450...-47-8-size9]`).
- `ttp checks --target origin/ltx-rt` on deda19f1dca6: 4 checks passed (state/runs/3563/checks.log).
- Lean-code review (tt-ponytail-review lane, opus, fresh context) on d2d8d48f435: verdict pass, no must-fix; one
  nice-to-have (the table comment named the old bar): fixed in deda19f1dca, a comment-only change.
- Device check: chain `chain998` (ttp detach, run 3563) submitted blx04 broker job 234 (preemptable, limit 600 s,
  one model load): `run998.sh deda19f1dca...`, plan `default=hf-t2v-6s-8/3,hf-t2v-10s-8/3`, no switch set.
  Results: `/home/smarton/fasth3/data/t998/out/<cell>/results.jsonl`, job log `out/batch-land/run.log`,
  chain files `tt-project/t998/chain998.{state,log,results,done}`. Data folder is ledger entry #6603 on blx04.

Next steps:
1. `python3 tt-project/t998/check998.py` (exit 0: no low-res line at 6 s, 'low-res first stage: 2 of 8 forwards'
   at 10 s). Quote its lines and both timed clip times in the hand-off. With no switch set HyperFlow text also
   runs Sol-Attn by default, so the times sit below the dense 9.44 / 10.80 s of t884: say so.
   A failed job: quote its last 20 log lines and first error line before naming a cause.
2. In the worktree: `git fetch origin ltx-rt`; `git diff --numstat origin/ltx-rt...HEAD` (size check: +4/-5);
   `ttp push --detach` (refused: hand off needs_review with the exact head).
3. After the landing: `ttp note "landed: <sha> <what> <PST time>"`; note to sulphur
   (`ttp note --reply 0eefcd99e702e429 "..."`, else `ttp note --to sulphur`), ending `[Authored by AI]`: the sha,
   that it removes the HyperFlow 6 s low-res default only, the cost (9.44 -> 10.80 s), no off switch needed once it
   serves this commit.
4. `tp-commit` the chain files and this note; `tp-commit --check`; result.json with `message` (the chat reply).
