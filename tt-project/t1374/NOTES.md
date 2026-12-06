# Task 1374: schedule exabox-automove timed out twice (2026-12-05)

- Cause: from about 16:07 PST the tunnel behind the shared exabox connection was nearly stalled while
  `fasth3-exabox-conn up` said up; automove's remote calls had no time limit and hung until the schedule's 240 s kill
  (16:11 and 16:22 PST). At about 16:30 PST the tunnel went down (`fasth3-exabox-conn diagnose`: "verdict: tunnel
  down: the tunnel port on blx04 refuses the connection (the user's Mac keeps the tunnel)"; "evidence: no listener
  on 127.0.0.1:22788 (ss -ltn): nothing was opened").
- Fix: commit c32c43d08cb5 and the one after it on fasth3-opt: `exabox/submit.sh` automove (helpers `am`, `am_end`),
  `exabox/test_automove_time.sh` (6 checks, CPU-only), `exabox/EXABOX.md`.
- Done: the test 6 of 6, `test_submit_time.sh` 3 of 3, a hand run rc 0 with the connection down, the schedule's own
  runs rc 0 since 16:29 PST.
- Left: the live run of the new remote call (flock, timeout, automove.out on the login node). `t1374/live-check.sh`
  does it as the hand-off's `on_pass_cmd` once `fasth3-exabox-conn up` passes, and writes the `done` hand-off itself.
- If you were woken: the live check failed. Read its output (given with the wake; files `t1374-live.*` in the run
  folder it names). A lost connection or a busy lock: hand off `waiting` again with the same `retry_when` and
  `on_pass_cmd`. Missing flock/timeout or missing files on the login node: fix the remote line in `submit.sh`.
- Follow-ups to file with the final hand-off are in `live-check.sh` (the `followups` list).
