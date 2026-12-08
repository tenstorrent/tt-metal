# Task 1489 notes (run 5674, 2026-12-08)

## Done
- Host check (coordinator item 1): `tt-project/harness/checks/h3-host-tests.sh` collects
  `test_flash_minimax_h3.py` (harness repo commit 3c04a040; tp-commit refuses harness/ paths, the harness is its
  own repo). Check host copy re-staged (`fasth3-checks-stage yyz2-d26u02 --checks`, ledger #8214).
  `ttp checks --target origin/ltx-rt --fresh` on 74111facfc6f: 4/4 passed on yyz2-d26u02, h3-host-tests
  771 passed, 3 skipped (750 before the Flash file). Log: tt-project/state/runs/5674/checks.log.
- Step 1, read from logs (tree ddc859a8060c, JIT cache /home/smarton/fasth3/data/t1444/jit, each job ended by its
  limit inside the construction warm-up, `MINIMAX_H3_DYNAMIC_LENGTH=0`): job 777 stopped at "Warming audio 4/12"
  (44 s/it), job 992 at "Warming audio 11/12" (52 s/it), job 997 at "Warming prompt layouts 250/355" (audio done
  in 79 s; the prompt items ran at 1.23 it/s). Each job got further only because the ones before had filled the
  kernel cache, so NO job has run fully warm yet. Estimate for a warm run: 129 s (load) + 79 s (audio) + about
  289 s (355 prompt items) = about 497 s before the warm-up clip and the timed clip: no room, or none to spare.
- Rig (project root, tp-commit 662265483f41): `tt-project/t1489/{run1489.sh,prep1489.sh,chain1489.sh,blx04-submit.sh}`.
  `run1489.sh <commit> <label> 570` = one broker job; verdict in
  `/home/smarton/fasth3/data/t1489/out/<label>/e2e.json` (with the clip's sha256), log `run.last.log` beside it.
  CPU proofs on 74111facfc6f: `check` mode ok, collect ok (`test_flash_end_to_end[NOTSET-4x8-fl2va-6fwd-10s]`).
- Step 1's one as-is job: chain `a1`, label `asis1`, tree 74111facfc6f, broker job 155 (submitted 10:52 EST),
  detached as `chain1489a` (`$TTP_RUN_DIR/chain1489a.rc`; `tt-project/t1489/a1.done`, `a1.log`).

- Step 2 (commit 57a512c81788, task branch): `test_pipeline_flash_minimax_h3.py` builds with `warmup=False` and warms
  its own request with two `warm_quietly(..., warmup_steps=None)` calls (1st compiles, 2nd captures the denoise trace)
  before the timed call. Committed with `SKIP=check-models-do-not-import-tests`: that hook fails on
  models/tt_dit/tools/diffvae_bench.py:756, which is the same on origin/ltx-rt (not mine, LTX tool: left alone).
- As-is job 155 started 10:57:33 EST; at 11:02:34 it was at prompt layout 40/355 (1.0 s/it): cannot end in time.
- Rig: `run1489.sh` 4th arg = test key (default `4x8-fl2va-6fwd-10s`), `chain1489.sh <name> <commit> <label> [<key>]`,
  `drive1489.sh <wait file> <chain args>` (waits for an earlier chain's .done, then runs the chain).
- Step-3 job: detached `chain1489b` = drive1489.sh a1.done b1 57a512c81788 fit1 (tree copy and CPU collect done).
  Verdict: /home/smarton/fasth3/data/t1489/out/fit1/e2e.json; `tt-project/t1489/b1.done`.
- 11:00 EST: task 1488's floor cells ARE on origin/ltx-rt (5bcd3f6c3bd6 tip; TABLE_FLOOR_FLAG in the Flash test
  file): the lean cuts of review 1515 are in scope for Goal B.

## Next
1. Read out/asis1/e2e.json (step-1 verdict) and out/fit1/e2e.json (Goal A; its clip_sha256 is Goal B's base).
2. Goal B cuts as a second commit on the task branch (list: spec, tt-project/state/runs/5667/ponytail.json, review
   1515's two items), CPU tests (test_flash_minimax_h3.py, tests/unit/test_minimax_h3_adaln_precompute.py,
   test_minimax_h3_agmm_pins.py) with the build env through `fasth3-cpu`; then prep + collect + one device job:
   `ttp detach chain1489c --idle-ok "waits on the blx04 broker" -- bash tt-project/t1489/drive1489.sh
   <root>/tt-project/t1489/b1.done c1 <head> cuts1 <key>` (key `4x8` if the one-value parametrize went). Its
   clip sha256 must equal fit1's.
3. Per commit: land branch off origin/ltx-rt with the code commit only (57a512c81788, then the cuts), numstat under
   400, `ttp checks --target origin/ltx-rt`, `ttp slop`, ponytail lane (fresh opus subagent,
   `$TTP_RUN_DIR/ponytail.json`), `ttp push --detach`, `ttp note "landed: <sha> ..."`. Then result.json (message in
   EST with links), obligation o569, tp-commit of tt-project/t1489 files (`tp-commit --check`).
