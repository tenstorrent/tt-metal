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

## Clip-level A/B (added 19:30 PST 11-27)

- Driver `drive_t901.py`, job script `clip901.sh`, chain `chain901c.sh` (spec `spec-clip901.txt`), launched detached as
  `chain901c`: it waits for `chain901.done`, runs only if that holds 0, then up to 4 blx04 broker jobs of 600 s.
- Arms (blocks, first clip of a block untimed, two at process start): `held` = H3_SOL_HOLD=1 with the plan patched
  out in the driver (cache-off-10s), `cache` = H3_SOL_HOLD=1 as coded (cache-on-10s), `sol` = no hold. held and cache
  are timed in one job; fox seeds 0-2, 243 frames, 8 forwards, tau 1.13. Own weight links in
  `/home/smarton/fasth3/data/t901/dit_cache` (copied from t890's), own JIT cache `/home/smarton/fasth3/data/t901/jit`
  (cold: the first clip job mostly compiles).
- Results: `/home/smarton/fasth3/data/t901/clip/results.jsonl`, log `.../clip/batch/run.log`, end marker `.../clip/done`.
- Read them: `python3 tt-project/t901/fasth3_ab.py table <results.jsonl> --reconcile held cache forwards |
  tt-project/harness/bin/fasth3-reconcile`; per record `counts` must show sparse 400, mask_held 350 for held and cache
  (0 for sol) and plan_given 400 only for cache; `md5_video` and `md5_audio` of cache must equal held's per seed.
- Next, once both chains ended: op-level numbers from `/home/smarton/fasth3/data/t901/ab/ab/{results.jsonl,check.json}`,
  the bucket check (`fasth3-reconcile bucket "balance pre-pass" 1.13 50 <saving ms a step> "t901 op A/B"`), task 890's
  verdict, then rebase onto origin/ltx-rt, `ttp checks --target origin/ltx-rt`, `ttp slop --diff <base>..HEAD`, hand-off.

## Run 3326 (20:20 PST 11-27): rebased, chains relaunched

- No device job of this task ran before 20:10 PST: the old `blx04-submit901.sh` refused whenever any FastH3 job ran or
  waited (60+ refusals), and two `chain901.sh` drivers ran at once. All three old drivers were stopped with
  `ttp detach --stop`. The wrapper now submits through `harness/bin/fasth3-blx04-locked-run` (rank 3, admitted in turn);
  retry window 600 tries x 60 s.
- Rebased onto origin/ltx-rt 006e48b30d3 (Python-only changes there: no rebuild). Code commits are now a9964190733 and
  11b30934a98; my diff base is c0bfd04709a (task 871's head). The two CPU tests pass on the rebased head.
- Chains: `chain901d` (chain901.sh) and `chain901e` (chain901c.sh), rc files in tt-project/state/runs/3326/.
  Wait probe: `bash tt-project/t901/probe901.sh`. `ttp checks --detach --target origin/ltx-rt` result:
  `ttp checks --result tt-project/state/runs/3326`.
- Update 2 answered: a reuse call skips the balance kernel's planning (readers take unit tables from the plan page; the
  balance core reads the partner page and runs only the swap exchange). Left: mask read and step plan pages (0.39 ms
  a call) and member tables (0.77).
- Ponytail lane ran in run 3279 on this diff (the rebase changed none of it). The #912 follow-up was listed in run
  3326's hand-off: before listing it again, look for it in `ttp task FastH3 list`.
- Next wake: chain901.done = 0, then /home/smarton/fasth3/data/t901/ab/{dev,ab,bal}/run.log, ab/ab/check.json
  (`reuse_eq_build` true), ab/ab/results.jsonl (ms a call per arm), clip/results.jsonl
  (`fasth3_ab.py table ... --reconcile held cache forwards | fasth3-reconcile`), the bucket check against 1.13 ms,
  task 890's verdict, `fasth3-gap-row plan-cache`, o93 receipt, hand-off.
