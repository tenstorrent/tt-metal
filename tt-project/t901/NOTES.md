# t901 notes (plan cache for held masks)

- Code: 38e769ecd08 (plan cache stage 1 + H3_SOL_HOLD, default off), 7b803fb972e (review fix: reuse keeps the
  start-of-call wait). Base: 4a07ea81556 (ltx-rt d7b4928b5ca + task 871's two commits).
- CPU build: build_Release in this worktree, done 19:02 PST 11-27 (host files unchanged since; later commits touch
  only kernels, which compile on the device, and tests).
- CPU tests: test_lowres_steps_minimax_h3.py::test_sol_hold_starts_afresh_every_generation and
  ::test_lowres_stage_never_runs_sol pass; the first fails on the base pipeline file (TypeError: missing 'hold').
- Device chain: `ttp detach chain901b ... bash tt-project/t901/chain901.sh` (state chain901.state, results
  chain901.results, end marker chain901.done). Job script ab901.sh, blocks with markers under
  /home/smarton/fasth3/data/t901/ab/<block>/done:
  - dev: test_plan_reuse, test_balance_masks_per_call, test_balance_trace_masks, test_determinism
  - ab: test_t901_ab.py (10 s shape, real Sol mask, arms none/build/reuse, 6 rounds x 10 replays, traced and eager);
    results.jsonl and check.json (reuse_eq_build must be true)
  - bal: test_balance, test_balance_passes
  First job is the first JIT compile of the changed kernels: a compile error shows in ab/dev/run.log.
- Next: read the chain's results; ms a call per arm (median), x 50 calls a step, x 350 reuse calls a 10 s clip;
  `fasth3-reconcile bucket "balance pre-pass" 1.13 50 <saving ms a step> "t901 op A/B"`; then the clip-level A/B
  (H3_SOL_ATTN=1 H3_SOL_TAU=1.13, H3_SOL_HOLD=0 against 1), task 890's verdict, rebase onto origin/ltx-rt,
  `ttp checks --target origin/ltx-rt`.
