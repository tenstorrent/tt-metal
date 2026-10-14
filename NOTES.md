# t512 notes (resume here)
Deliver t509 code commits 84538e83ee6 + 73feec17564 (review #510 PASSED) to draft PR 60209 (branch ttp/ltx23-main-pr, head 2981ef5d2a9).

## 2026-10-14 ~14:20 PDT: step 1 (e2e) running as a detached chain
- Box check: g15blx02 broker in a health-gate glx_reset with a 3 h queue backlog, and it has no LTX-2.3 weights (and
  the /home cap); blx03 paused until tray 2 is replaced; exabox has no 'dit' partition and no fasth3 dir -> not usable.
  blx01 rebooted 13:44 PDT, fabric-check ok, live LTX running; fasth3-box-health blx01 still "mid-recovery" (failed
  bridge-reset job 524) -> blx01-submit.sh retries until it passes.
- Driver: t512/chain512.sh (ttp detach --resumable t512-chain). Setup on blx01 /var/tmp/fasth3/t512/pr: /var/tmp/fasth3/t48 is gone, so
  (t482 pattern) git-archive tars of 73feec17564 + submodules (head/tracy/tt-cluster-descriptors/umd.tar, sent 14:00 PDT),
  python env /var/tmp/fasth3/t460/python_env; first launch (run 1914 t512-chain) died rc 128 on the missing t48, then e2e via blx01 broker, one retry
  on cold-JIT timeout. Marker t512/chain512.done (rc); log t512/chain512.log; job log t512/logs/e2e_job<ID>.log.
- On wake: quote third PERFORMANCE table of the job log verbatim (commit, cmd, job id). Then step 2: git fetch, check
  origin/ttp/ltx23-main-pr == 2981ef5d2a9, branch at 73feec17564, `ttp push --own --detach` (pr_branch ttp/ltx23-main-pr).
  Step 3: gh pr edit 60209 body. Clean blx01: rm -rf /var/tmp/fasth3/t512 (pr build, tars, jit-pr, out_*).
  Relaunched as ttp detach --resumable t512-chain2 (run 1914).
