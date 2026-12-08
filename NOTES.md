# Task 1489 notes (run 5674, 2026-12-08)

## Done
- Coordinator item "First" (10:40 EST): `tt-project/harness/checks/h3-host-tests.sh` now lists
  `test_flash_minimax_h3.py` (harness repo commit 3c04a040; the harness is its own git repo, so tp-commit
  refuses it: committed there by file name). Locally under the check's own flags on ltx-rt 74111facfc6f:
  19 passed in 8.00 s (`tt-project/state/runs/5674/flashhost.log`). Check host copy re-staged
  (`fasth3-checks-stage yyz2-d26u02 --checks`, STAGE_OK 10:43 EST; `fasth3-checks-spill-pre` rc 0).
  Proof run: `ttp checks --target origin/ltx-rt --fresh --detach` on 74111facfc6f, pid 1928859,
  output `tt-project/state/runs/5674/checks.out`, rc file `checks.rc` (was at 2/4 on yyz2-d26u02 at 10:58 EST).
  Read: `ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/5674`; expect h3-host-tests
  769 passed (750 + 19).
- Step 1 read from logs (jobs 777, 992, 997 on tree ddc859a8060c, `/home/smarton/fasth3/data/t1463/out/e2e{3c,4e,5e}`):
  the case as it is cannot fit 565 s even on a warm kernel cache: with MINIMAX_H3_DYNAMIC_LENGTH=0 the
  construction warm-up walks the full 355-item prompt-encoder product (343 s for 250 items in job 997;
  estimate about 598 s before the clip).
- Step 2 decision: test-only light warm-up: `create_pipeline(..., warmup=False)`, then
  `warm_quietly(pipeline, PROMPT, warmup_steps=None, **gen)`, then the timed `run_warm_generation`
  (precedent: test_pdd_render_minimax_h3.py, test_e2e_wall_minimax_h3.py). A warm-up job of its own cannot
  help: only the on-disk kernel cache carries over between jobs.

## Next
1. Rig in project root `tt-project/t1489/` (model: `tt-project/t1463/run1463.sh` lines 22-120, `job1463.sh`,
   `t1444/prep1444.sh`): run1489.sh, prep1489.sh, blx04-submit.sh (template copy), chain1489.sh, spec
   (TIMEOUT=600, budget 570). Data under `/home/smarton/fasth3/data/t1489/`. tp-commit it.
2. Edit the device test (step 2), commit, tree copy of that head, CPU collect proof, one job. Its mp4 sha256
   (`$O/home/h3_flash_artifacts/fl2va_flash_1344x768_10s_6fwd.mp4`) is the Goal-B base.
3. Goal B cuts (see spec + runs/5667/ponytail.json), CPU tests, one device job with the same mp4 sha256.
4. Per commit: land branch off origin/ltx-rt, checks, slop, ponytail lane, `ttp push --detach`, landed note.
