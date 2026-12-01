# t1070 notes (per-request dense step count for Sol, H3_SOL_DENSE_STEPS_JOB)

- Code + tests: commit 4366b7002057 on this branch (base origin/ltx-rt 8f79ff9811f4). 99 added lines.
- Tests (checks env, see result of task 1025 for the command): test_trace_release_minimax_h3.py and
  test_sol_schedule_minimax_h3.py, 252 passed.
- Device job: blx04 broker job 784, submitted 19:18 PST 11-30 with `tt-project/t1070/blx04-submit.sh
  tt-project/t1070/spec-sw.txt` (600 s, preemptable). Log /var/log/tt-device-broker/2026-12-01_031834_784.log.
  Output /home/smarton/fasth3/data/t1070/out/4366b7002057-sw/ (results.jsonl, setup.json, verdict.json, clips,
  batch/run.log). Rule: tt-project/t1070/RULE.txt (written before the job). Exit 0 = ran, verdict in verdict.json;
  7 = preempted or out of time: resubmit the same spec (it starts over); else failed: read the log's first error.
- Ledger: blx04 change #6784 (data folder /home/smarton/fasth3/data/t1070).
- Obligation o350: progress recorded at each milestone; receipt once landed and judged.

Next steps after the job: judge verdict.json; ttp checks --target origin/ltx-rt on the land branch
(`git switch -c ttp/t1070-ltx-rt-per-request-count-of-dense-forwar-land origin/ltx-rt`, cherry-pick 4366b7002057 with
SKIP=check-models-do-not-import-tests); ttp push --detach; notes `result:` and `landed:`; note to sulphur; then step 0
of the folded #1067 follow-up (prompt-encoding reuse).
