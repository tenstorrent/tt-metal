# Task 1560: land Flash 15 s from text on its own rung 109568 (cell floor-15s-text of task 1526)

State at 21:20 EST 12-08 (run 5931, handed off waiting; only device steps are left).

## Done
- Code commit (cherry-pick of f56c19aae289 + the one-line comment nit; the multi-line test nit is left):
  792fc47a7c2d9d4a3a9e20ec27e43f4abc7f3caf on origin/ltx-rt 5c9369c8e26e (rebased once at 21:11 EST from
  dc7702ded9e9 on 7a06b31c9dfe; same patch-id). Land branch: ttp/t1560-land-flash-15-s-from-text-on-its-own-run-land
  (code commit only), checked out in the land worktree tt-project/worktrees/t1560-land. +34 lines.
- Review lane (opus subagent) on dc7702ded9e9: pass, no findings (ponytail.json of run 5931 names 792fc47a7c2d
  with reviewed_head dc7702ded9e9: same patch-id).
- ttp checks --target origin/ltx-rt: 4 checks passed on dc7702ded9e9 and again on 792fc47a7c2d at 21:15 EST
  (run 5931 checks.log; test_flash_minimax_h3.py 38 passed on the spill host). With the base's pipeline file the head's test file gives 1 failed, 37 passed
  (test_a_ladder_gains_the_table_floor_rungs...[MiniMaxH3FlashPipeline-None-added0]): the test sees the change.
- Drivers in tt-project/t1560/ (project root, committed with tp-commit): blx04-submit.sh, run1560.sh, chain1560.sh,
  bytes1560.py, go1560.sh. Tree copy of the head: /home/smarton/fasth3/data/t1526/tree-792fc47a7c2d.

- Gap table: fasth3-rows-owners.json has no row for this cell (12 rows, none of Flash): no fasth3-gap-row.
- Obligation o569: progress recorded at 21:13 EST; the receipt is owed after the landing.

## Open waits
- Shared build key f1d42f712847 (/home/smarton/fasth3/data/builds/f1d42f712847), built cold by another task
  (fasth3-build --tree 682983c5694f, pid 817521) since 20:55 EST; finished marker .fh-build-ok. At 21:15 EST it was
  still in its package fetch (git clone of nlohmann/json, about 90 kB/s, 162 MB so far): slow, not hung. Never stop
  it. run1560.sh names this build. If it ends without the marker, go1560.sh exits 4 and prints the build command.
- blx04 hold (coordinator updates 21:07 and 21:15 EST): no device job until `fasth3-box-health blx04` passes
  (sulphur's estimate about 22:20 EST, 23:00 EST at the latest).

## Exact next step
1. `bash tt-project/t1560/go1560.sh` from the project root (inside a worker run; light tier is enough). It rebases
   the land branch itself if ltx-rt moved, makes the tree copy and starts the chain on that exact head.
   Exit 0: chain started (ttp detach chain1560; wait on `test -e tt-project/t1560/chain1560.done`, then a
   standard run). Exit 4: start the build as the line says, wait on its marker. Exit 75: build or box not ready,
   wait again. Exit 3: a standard run must judge (rebase conflict, another build key, dirty land worktree).
2. Chain done: read /home/smarton/fasth3/data/t1526/BYTES-1560.txt (needs `BYTES TOTAL: 6 of 6 SAME`) and
   RESULT-1560.txt (seconds per clip). Not identical: land nothing, hand back what differs.
3. Identical: check `git diff --quiet $(cat tt-project/t1560/go1560.head) origin/ltx-rt -- models/tt_dit/pipelines/minimax_h3`
   after a fetch says whether the tested head still stands for the tip (the push rebases; a Flash file moved under
   it means one more device run on the new head). Then `cd tt-project/worktrees/t1560-land && ttp push --detach`;
   `ttp note "landed: <full sha> ..."` (26.13 against 28.01 s, author's table 24.58 s, off switch
   MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load); `ttp note --to sulphur` (same, VBench subject consistency -0.0079 and
   -0.0060, the coordinator's note of 20:00 EST 12-08 already lets it drop the off keys; ends `[Authored by AI]`);
   `ttp task FastH3 superseded 1526 <sha>`; `ttp obligation receipt o569 "<evidence>"`; result.json with no_push
   naming the landed commit.
