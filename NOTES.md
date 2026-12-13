# Task 1788: an untraced audio decode releases the kept trace of its clip length

DONE (run 7076, 14:59 PST 12-13): LANDED on ltx-rt as 608e213b7de3e238bca3125ff11bd90f876da76b
(fast-forward of b5fe2096ada7; the tip had not moved, so no rebase and no conflict with task 1783).
- The coordinator's update said tasks 1781 and 1783 were past their device jobs (DEVICE DONE 14:30 and 14:13 PST).
- Three test files on the land head: 57 passed, 71 subtests. `ttp push` reran the required checks on yyz2-c31u02 and pushed.
  Push log: tt-project/state/pushes/t1788-20261213-225627-2532824.log
- Note to sulphur: d4f2cc305e28703e. Receipt on o868 recorded.
- Nothing is left. A later 2-line clean-up (vocoder_ltx.py L496-497 now redundant) is a review note, not owed.

## Earlier state (run 7067)
State at the hand-off of run 7067 (14:1x PST 12-13): written, tested, reviewed; NOT landed.
Landing waits behind the device jobs of tasks 1781 and 1783 (the owner's agent, message 5454).

- Code commit on the task branch: 608e213b7de3e238bca3125ff11bd90f876da76b (base b5fe2096ada7).
  3 lines in `Vocoder.forward_device_BTC` (untraced branch), 1 comment line in the H3 pipeline warm-up,
  the test helper `decode()` and one new CPU test.
- Test id: models/tt_dit/tests/unit/test_h3_audio_ccl_preparation.py::PreparationTest::test_under_the_hold_an_untraced_decode_releases_only_its_own_trace
  head: passed. With the vocoder file of b5fe2096ada7: FAILED ((True, True) != (False, True)); the file then gives 1 failed, 23 passed.
  The three audio trace test files on head: 57 passed, 71 subtests (56 on the tip + the new one).
- How to run them (the repo conftest needs a built tree):
  PYTHONPATH=$PWD:/home/smarton/fasth3/tt-metal/ttnn:/home/smarton/fasth3/tt-metal/tools /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. --confcutdir=. --noconftest -q -p no:cacheprovider <files>
- pre-commit on the three files: clean but for `check-models-do-not-import-tests`, which fails on
  models/tt_dit/tools/diffvae_bench.py:756 (an LTX tool, same as origin/ltx-rt, not touched; LTX work is stopped).
  The commit was made with SKIP=check-models-do-not-import-tests for that reason only.
- Review (ponytail lane, opus, fresh context): Verdict Ship on 608e213b7de3, no block. Two notes: one fixed
  (the kept-trace check can fail again), one left (vocoder_ltx.py L496-497 now redundant, -2 lines later).
  Verdict file: tt-project/state/runs/7067/ponytail.json.
- `ttp checks --target origin/ltx-rt --host local` on 608e213b7de3: 4 checks passed (14:17 PST 12-13; run 7067 checks.out).
  `--host yyz2-c31u02` is wrong: it sends the local script checks there (exit 127).

## Next step (once tasks 1781 and 1783 are in review, done, cancelled or failed)

1. In this worktree, on the task branch:
   git show ttp/t1788-audio-decode-traces-release-a-length-s-k:tt-project/t1788/land.sh > $TTP_RUN_DIR/land.sh && bash $TTP_RUN_DIR/land.sh
   It makes the land branch at the ltx-rt tip, cherry-picks the code commit and runs the three test files.
   Exit 2 with a conflict: task 1783 edits the same pipeline module elsewhere; keep its lines, ours is one comment line.
2. `ttp checks --target origin/ltx-rt --detach` on the land branch, then `ttp push --detach` (`--land` if refused for no landing step).
3. After the landing: `ttp note "landed: <40-character sha> ..."`, one `ttp note --to sulphur` (under 1000 characters,
   ends [Authored by AI]: the commit, one line on what it guards, no key to set, no change for normal jobs),
   `ttp note "SENT hardening: <note id>"`, `ttp obligation receipt o868 "<sha>"`, result.json with `message` for chat c3897f6.
4. The wait probe also passes at 21:00 PST 12-13 (epoch 1797224400). If 1781 or 1783 is then still running: `ttp note "WAIT hardening: still behind task <N>"` once, land nothing, hand off `waiting` again with the probe without its time clause.
