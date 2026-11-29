# t998 notes (HyperFlow 6 s low-res default out of ltx-rt)

State at 18:22 PST 11-28 (run 3572): LANDED.
- Coordinator's decision of 18:05 PST: land now, do not wait for the 10 s job; the landing rests on job 234.
- Landed `73929e4fc67ebac2ec2931675e953f3419c58d93` on origin/ltx-rt at 18:17 PST (push marker
  `state/pushes/t998-20261129-021545-2541355.json`). `ttp push` rebased the pushed head a10ecc4170e over 7af11e9b34e
  (#997); same patch id bbe95d36a0. 2 files, +1/-2 lines: the row is out, the test moves the cell to the
  full-resolution list. The table comment is ltx-rt's own again: the lean-code review blocked the reworded one on
  486c5115da8 (it claimed a background-stability bar for all rows with no backing in the repository), so it came
  back out; second review on a10ecc4170e: pass (state/runs/3572/ponytail.json).
- On a10ecc4170e: the three host test files 288 passed; `ttp checks --target origin/ltx-rt` 4 checks passed
  (state/runs/3572/checks.log).
- Notes: `landed:` note 18:17 PST; sulphur note eabd18b5a889bf59 (`--reply 0eefcd99e702e429` is refused: that id is
  our own note, so it went with `--to sulphur`); progress on o93.
- Late check: the hold on blx04 ended and chain998b submitted the 10 s job, broker job 243, at 18:20 PST (tree
  0de85aa3fc5: the same row removal before the rebases; it differs from the landed commit by the comment and by
  the unrelated policy rows of cc5324750d4 and 7af11e9b34e).
- The wait's `on_pass_cmd` is `python3 tt-project/t998/final998.py`: chain ended 0 and every 10 s clip logged
  `low-res first stage: 2 of 8 forwards` -> it writes the done hand-off (final998.json, numbers filled in). Else it
  exits 1 and wakes the task with the first error line and last 20 log lines: judge it; a fault in the commit is
  fixed forward on ltx-rt (a new commit, never a revert of others' work).

Earlier state, 17:47 PST 11-28 (run 3567), kept for the record; its next steps 1-4 are done:
- Code: branch `ttp/t998-take-the-low-res-first-steps-default-for` in `tt-project/worktrees/t998`, one commit
  `0de85aa3fc55e67b9c3db5443e5dfbe8e136a068` on origin/ltx-rt tip bfbf5d7663d (+4/-5 lines, 2 files): the row
  `(HYPERFLOW_V1, 47, 48, 84, 8)` is out of `LOWRES_DEFAULTS`; the test moves that cell to the full-resolution list;
  the table comment names background stability as part of the bar. It is deda19f1dca rebased (same patch id
  29e28fec87): ltx-rt had gained d67148c1091, 62bf0f7aa2d, bfbf5d7663d, which touch only policy.py rows and tests.
- Tests on 0de85aa3fc5: `test_lowres_steps_minimax_h3.py`, `test_policy_minimax_h3.py`,
  `test_sol_schedule_minimax_h3.py` 288 passed (run as h3-host-tests.sh does). On the base pipeline the new case
  `test_other_requests_stay_at_full_resolution_by_default[9297f450...-47-8-size9]` fails.
- `ttp checks --target origin/ltx-rt` on 0de85aa3fc55: 4 checks passed (state/runs/3567/checks.log).
- Lean-code review (tt-ponytail-review lane, opus, fresh context) on 0de85aa3fc5: verdict pass, no block; one note
  (the comment's bar holds for the three rows left: the final sheet has lowres-b7-6s-4, lowres-v1t-10s-4 and
  lowres-hf-10s-8 as pass). Verdict file: state/runs/3567/ponytail.json.
- Device check, first job: blx04 broker job 234 (17:21-17:29 PST, on deda19f1dca, no switch set, 6 s then 10 s in
  one process) FAILED, exit 1. The 6 s part is good: 3 clips, no low-res line, flags dddsssss, timed clips 9.01 and
  8.93 s (first, untimed: 29.75 s). The 10 s clip logged `low-res first stage: 2 of 8 forwards at latent 32x56`,
  ran its 2 low-res and 6 full-resolution steps, then died in the audio decode:
  `RuntimeError: audio CCL is not prepared for this decoder/shape; warm before capture` (vocoder_ltx.py:497).
  Cause: the driver's known limit (#809, #828, #973): with warm-up off, a second clip length in one process meets
  the first length's live audio trace. Not the commit; a served worker cannot hit it. Log:
  `/home/smarton/fasth3/data/t998/out/batch-land/run.log`.
- Device check, second job: `run998.sh` and `chain998.sh` now take one clip length. Chain `chain998b` (ttp detach,
  run 3567, pid 196691) runs `chain998.sh 0de85aa3fc5... 10`: one 10 s job (key land10.1, limit 600 s, preemptable)
  on tree snapshot `/home/smarton/fasth3/data/t998/tree-0de85aa3fc55`. At 17:40 PST blx04 was paused by sulphur for
  tt-buddy's broker update (ends 19:30 PST at the latest, or when the broker restarts); the chain waits on
  `fasth3-box-health blx04` itself (every 120 s) and then submits. Results:
  `/home/smarton/fasth3/data/t998/out/hf-t2v-10s-8/results.jsonl`, job log `out/batch-land10/run.log`,
  chain files `tt-project/t998/chain998.{state,log,results,done}`. Data folder is ledger entry #6603 on blx04.
- User #1574 (17:44 PST): "Taking low-res HyperFlow 6 s out: agreed, go ahead. Leave the other two as they are."

Next steps:
1. `python3 tt-project/t998/check998.py` (exit 0: no low-res line at 6 s, 'low-res first stage: 2 of 8 forwards'
   at 10 s). Quote its lines and both timed clip times in the hand-off. With no switch set HyperFlow text also
   runs Sol-Attn by default, so the times sit below the dense 9.44 / 10.80 s of t884: say so. The 6 s clips ran on
   deda19f1dca (job 234), the 10 s clips on 0de85aa3fc5: say so.
   A failed job: quote its last 20 log lines and first error line before naming a cause.
2. In the worktree: `git fetch origin ltx-rt`; if the tip moved, rebase (then host tests and `ttp checks --target
   origin/ltx-rt` again); `git diff --numstat origin/ltx-rt...HEAD` (size check: +4/-5); `ttp push --detach`
   (refused: hand off needs_review with the exact head).
3. After the landing: `ttp note "landed: <sha> <what> <PST time>"`; note to sulphur
   (`ttp note --reply 0eefcd99e702e429 "..."`, else `ttp note --to sulphur`), ending `[Authored by AI]`: the sha,
   that it removes the HyperFlow 6 s low-res default only, the cost (9.44 -> 10.80 s), no off switch needed once it
   serves this commit. `ttp obligation progress o93 "<landed sha>"`.
4. `tp-commit` the chain files and this note; `tp-commit --check`; result.json with `message` (the chat reply).

## Done (18:40 PST 11-28)
- Landed: 73929e4fc67 on ltx-rt at 18:17 PST. The landing rests on blx04 job 234 (6 s clips at full resolution).
- The clean 10 s job followed: blx04 job 243 (18:20-18:34 PST, tree 0de85aa3fc5) ended 0; every clip logged
  `low-res first stage: 2 of 8 forwards at latent 32x56`; timed clips 14.64 and 14.77 s (Sol flags dddddsss).
- `final998.py` passed and wrote the done hand-off. Nothing is left to do.
- Data folder `/home/smarton/fasth3/data/t998`: the tree snapshots, kernel cache copy and weight links are removed;
  only `out/` (33 MB of job logs and result rows) is kept until ledger entry #6603 ends (12-05).
