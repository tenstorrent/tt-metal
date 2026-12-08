# task 1484: state at the first hand-off (2026-12-07 22:33 PST)

- blx04 job 992 (chain c1484a, label wx4e, arm e2e4e, 600 s preemptable) runs only
  test_flash_end_to_end[blackhole-4x8-fl2va-6fwd-10s] on land head ddc859a8060c. Queued behind 989-991.
- Follower f1484 (tt-project/t1484/follow1484.sh, detached from run 5486) submits at most one more job
  (chain c1484b: wx5e after a cut in the warm-up, wx4e again after a preempt). Never a third, never over 600 s.
- Checks: those of run 5482 never ran (stopped while waiting for a slot). Mine for ddc859a8060c were dropped
  when the notes commit 520ef4f33728 moved the branch head; started again for 520ef4f33728 (same code, plus
  NOTES.md) in run 5486. Do not commit on the task branch while they wait, or they are dropped again.
- Ledger: blx04 change #8151 (outputs under /home/smarton/fasth3/data/t1463/out/e2e4e and e2e5e).

On the wake:
1. cat /home/smarton/fasth3/data/t1463/out/e2e4e/e2e.json /home/smarton/fasth3/data/t1463/out/e2e5e/e2e.json
   and tt-project/state/runs/5486/f1484.log.
2. passed: report to task 1457 (hand-off message and a note). failed: first error line and last 20 lines of
   out/<arm>/run.last.log.
3. Both jobs "not ended": restructure (a job that only warms what the log shows still cold, then the test
   again under a new label case), never a longer timeout.
4. ttp checks --result tt-project/state/runs/5486; report a failure.
