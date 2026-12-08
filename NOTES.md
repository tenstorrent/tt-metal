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

## Next
1. Read `/home/smarton/fasth3/data/t1489/out/asis1/e2e.json`. If "passed" with room: Goal A needs no change (say
   so). Else (expected) step 2: test-only light warm-up in `test_pipeline_flash_minimax_h3.py`:
   `create_pipeline(..., warmup=False)` + `warm_quietly(pipeline, PROMPT, warmup_steps=None, **gen)` before the
   timed `run_warm_generation` (precedent: test_pdd_render_minimax_h3.py, test_e2e_wall_minimax_h3.py).
2. Step 3: `prep1489.sh <head>`, `run1489.sh <head> <label> check`, then
   `ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1489/chain1489.sh <n> <head> <label>`;
   one job of mine in the line at a time. Its clip sha256 is Goal B's base.
3. Goal B cuts as a second commit (list in the spec and in tt-project/state/runs/5667/ponytail.json), CPU tests
   (test_flash_minimax_h3.py, tests/unit/test_minimax_h3_adaln_precompute.py, test_minimax_h3_agmm_pins.py)
   with the build env through `fasth3-cpu`, one device job on that head: clip sha256 equal to the base.
   Lean cuts of review 1515 only if `git grep -q TABLE_FLOOR_FLAG origin/ltx-rt -- .../test_flash_minimax_h3.py`.
4. Per commit: land branch off origin/ltx-rt with code commits only, numstat under 400, `ttp checks --target
   origin/ltx-rt`, `ttp slop`, ponytail lane (fresh opus subagent, `$TTP_RUN_DIR/ponytail.json`), `ttp push
   --detach`, `ttp note "landed: <sha> ..."`. Then result.json (message in EST with links), obligation o569.
