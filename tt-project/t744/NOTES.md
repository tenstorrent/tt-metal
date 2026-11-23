# t744 notes (review of #731 + landing on ltx-rt), written 2026-11-23 01:02 PST by run 2874

Review verdict: PASS (lane verdict `tt-project/t744/ponytail.json`, head 837397d5d01, one note-level finding).

Landing stack on origin/ltx-rt 71ca37d3a62 (worktree `tt-project/worktrees/t731`):
- 6d1c5938810 8-thread torch cap
- 837397d5d01 LoFi ring SDPA default for pruned (10Eros) H3 (head)

CPU: the 15 tests by exact id pass. `ttp checks` first failed on 7 tests of
`models/tt_dit/tests/unit/test_ltx_dit_trace_reload.py` that fail the same way on the base tip
(`'Pipe' object has no attribute 'ccl_manager'`, since ae8338112ff, not ours). The push gate could not judge
them because pytest's summary had ", 158 subtests passed". Coordinator fixed the check script (harness a204346d);
the harness-side parser fault is upstream note 5d9ed920e78d3a66 (ttproject). Do not fix those tests.

E2e: chain `chain744` (detached from run 2874; rc `tt-project/state/runs/2874/chain744.rc`, state
`tt-project/t744/chain744.state`, log `chain744.log`, results `chain744.results`). blx06 broker only.
Arms: cold (job 504 first), land (head default, seeds 3,4), base (71ca37d3a62 + MINIMAX_H3_SDPA_MM_FIDELITY=lofi).
It writes `tt-project/t744/e2e.verdict`: `PASS <head> ...` only when 10 of 10 clips are byte-identical and
32 chips stay up. Exit codes: 20/21/22 an arm never completed, 23 two reboots, 30 compare failed, 40 chip drop.

Next step once e2e.verdict exists:
1. FAIL: push nothing; hand off blocked with the diff from `chain744.results` and `post744.log`.
2. PASS on 837397d5d01: `cp tt-project/t744/ponytail.json $TTP_RUN_DIR/ponytail.json` (same head, the push's lane
   gate reads it from the run dir), then `bash tt-project/t744/push744.sh` (fast-forward only; exit 3 = ltx-rt moved).
3. Wait on `bash tt-project/t744/pushed744.sh` (0 landed, 1 running, 3 ended without pushing) with on_pass_cmd
   `bash tt-project/t744/after-push744.sh` (ls-remote check, supersede 731, sulphur reply to ed19760ae661e3d2,
   blx06 cleanup, ledgers #5662 and #5748 closed, final hand-off).
4. If ltx-rt moved: rebase; if the new commits touch nothing the H3 e2e runs, push with the same e2e evidence and
   list the files checked (the lane must pass the new head); else one more e2e. At most 2 extra e2e runs.
