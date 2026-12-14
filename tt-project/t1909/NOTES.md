# t1909 state (kept here so the worktree head stays the checked head 3571d6fd2ac3)

Worktree NOTES.md has the plan and the state up to 11:15 PST 12-14. Since then (run 7468):

- 11:16 PST: ponytail lane (opus subagent) on bd1364aa100a: pass, no findings
  (state/runs/7468/ponytail.json). `ttp slop --diff c1386094baad..HEAD`: "models: magic +5" (the five block sizes).
- 11:17 PST: `ttp checks` started detached on head 3571d6fd2ac3 (state/runs/7468/t1909-checks.log, .rc).
- 11:17 PST: the one device job is started detached: `ttp detach t1909-job ... bash tt-project/t1909/wait-send.sh`
  (log and rc: state/runs/7468/t1909-job.log, t1909-job.rc). It reads the broker once a minute and sends tag proj1
  through the kit's send.sh once no job of tasks 1908, 1891 or 1895 runs or waits and the broker holds no reset.
  At 11:16 PST job 294 of task 1891 ran and job 297 of task 1908 waited.
  rc of the detach: send.sh's (0 done, 7 stopped on time: send the same tag again, it resumes at the next case;
  75 box never free within 3 h or 55 min without an end: probe and collect later with
  `send.sh probe|collect yyz2-d30u08 1909 proj1`).
- Order 6021 (Flash's factored linear layers) does not touch this task.

Next step once t1909-job.rc exists:
1. `tail -n 30 state/runs/7468/t1909-job.log`; the job's log is on the box in
   /mnt/raid/smarton/fasth3-d30u08/t1909/out/proj1/run-*.log.
2. `ssh yyz2-d30u08 cat /mnt/raid/smarton/fasth3-d30u08/t1909/out/proj1/loc.jsonl > tt-project/t1909/proj1.loc.jsonl`
   then `python3 tt-project/t1909/rows1909.py tt-project/t1909/proj1.loc.jsonl` (short table: AB after/before per
   case, OWN per arm, SAVED against task 1892's bytes, RUN ops and configurations).
3. Notes: `ttp note --reply 81cd187f30873517 ...` and `ttp note "ROWS encoder proj candidate: ..."`.
4. tp-commit the rows; result.json (no_push; self_check: the new test fails on the base's encoder with
   `['linear', 'minimal_matmul']`, test_policy_minimax_h3.py:626, run by box/dry1909.sh unitbase).
   Keep new notes in this folder: a new commit in the worktree needs `ttp checks` again.
