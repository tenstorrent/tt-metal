# Task 1560: land Flash 15 s from text on its own rung 109568 (cell floor-15s-text of task 1526)

State at 21:20 EST 12-08 (run 5931).

## Done
- Code commit (cherry-pick of f56c19aae289 + the one-line comment nit; the multi-line test nit is left):
  792fc47a7c2d9d4a3a9e20ec27e43f4abc7f3caf on origin/ltx-rt 5c9369c8e26e (rebased once at 21:15 EST from
  dc7702ded9e9 on 7a06b31c9dfe; same patch-id). Land branch: ttp/t1560-land-flash-15-s-from-text-on-its-own-run-land
  (code commit only). +34 lines.
- Review lane (opus subagent) on dc7702ded9e9: pass, no findings ($TTP_RUN_DIR/ponytail.json of run 5931).
- ttp checks --target origin/ltx-rt on dc7702ded9e9: 4 checks passed (run 5931 checks.log; test_flash_minimax_h3.py
  38 passed on the spill host). With the base's pipeline file the head's test file gives 1 failed, 37 passed
  (test_a_ladder_gains_the_table_floor_rungs...[MiniMaxH3FlashPipeline-None-added0]): the test sees the change.
- Drivers in tt-project/t1560/ (project root, committed with tp-commit): blx04-submit.sh, run1560.sh, chain1560.sh,
  bytes1560.py, go1560.sh. Tree copy of the head: /home/smarton/fasth3/data/t1526/tree-792fc47a7c2d.

## Open waits
- Shared build key f1d42f712847 (/home/smarton/fasth3/data/builds/f1d42f712847), built cold by another task since
  20:55 EST; finished marker .fh-build-ok. run1560.sh names this build.
- blx04 pause (coordinator update 21:07 EST): no device job until `fasth3-box-health blx04` passes.

## Exact next step
1. `bash tt-project/t1560/go1560.sh` from the project root (inside a worker run). Exit 0: chain started
   (ttp detach chain1560; wait on tt-project/t1560/chain1560.done). Exit 3: ltx-rt moved: rebase the code commit,
   move the land branch, `bash tt-project/t1526/mktree1526.sh <head>`, check `fasth3-build --key <head>` is still
   f1d42f712847, run it again. Exit 75: build or box not ready.
2. Chain done: read /home/smarton/fasth3/data/t1526/BYTES-1560.txt (needs `BYTES TOTAL: 6 of 6 SAME`) and
   RESULT-1560.txt. Not identical: land nothing, hand back what differs.
3. Identical: `ttp push` from the land branch; `ttp note "landed: <sha> ..."`; `ttp note --to sulphur`;
   `ttp task FastH3 superseded 1526 <sha>`; fasth3-gap-row if a row exists; `ttp obligation receipt o569`.
