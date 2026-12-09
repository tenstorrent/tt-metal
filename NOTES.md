# Task 1560: land Flash 15 s from text on its own rung 109568 (cell floor-15s-text of task 1526)

FINISHED at 23:40 EST 12-08 (run 5990): LANDED. Nothing is left to do for this task.
- On origin/ltx-rt: 632e733c626087492d717b6d6af0542bfe0d98a1 (pushed 23:31 EST by `ttp push` from
  tt-project/worktrees/t1560-land after 4 of 4 checks on that head; `git ls-remote origin refs/heads/ltx-rt` reads it).
  It is the exact head of blx04 job 338 (6 of 6 clips byte-identical; 26.359 / 26.134 / 26.195 s).
- Notes sent: `ttp note "landed: ..."`; sulphur note b1f77206ea6a797f, whose text the landed-claim check of
  `ttp note` garbled (it read this notes branch's head d07c2cda4cd9 and wrote "not landed" into three phrases), and
  its correction ef16d3c8e6bfa630 (scratch/note-sulphur-1560*.txt). Upstream follow-up named in the hand-off.
- `ttp task FastH3 superseded 1526 632e733c6260...` recorded; obligation o569 receipt recorded.
- No fasth3-gap-row: the gap table has no row for this cell.

Earlier state, kept for the record:

State at 23:32 EST 12-08 (run 5990).
- Landing head 632e733c626087492d717b6d6af0542bfe0d98a1 = the one code commit on origin/ltx-rt 14036f3c9c2f
  (rebased by go1560.sh; range-diff: unchanged against the reviewed 8cf1c0d10456).
- Exact-head device run: blx04 job 338 (23:19-23:26 EST, completed, one 600 s preemptable job). BYTES TOTAL: 6 of
  6 SAME against flashon-ron (f56c19aae289, job 255) and flashon-mo (4c8f8bd1563f, job 196). ON call times on the
  landing head: seed 44 26.359, seed 42 26.134, seed 43 26.195 s (mean 26.229 s). Copies of BYTES-1560.txt and
  RESULT-1560.txt: tt-project/t1560/ in the root (tp-commit).
- `ttp push` refused (exit 2): checks had not passed on 632e733c6260. `ttp checks --detach --target origin/ltx-rt`
  started 23:28 EST in tt-project/worktrees/t1560-land (result: `ttp checks --result tt-project/state/runs/5990`).
- Next: checks pass -> `cd tt-project/worktrees/t1560-land && ttp push --detach`; then step 3's notes below.

## Done
- Code commit, the only one on the land branch: 8cf1c0d104564db6f0b3999436898b28ba454e56 on origin/ltx-rt
  5c9369c8e26e (+40 -16 lines, 3 files). It is the cherry-pick of f56c19aae289 with the review's code nit folded
  in on the coordinator's order of 21:20 EST: the base pipeline's `_ladder_with_floor_rungs` reads one hook,
  `_own_ladder_rungs` (the table-floor rungs by default), and Flash overrides only that hook (floor + text rungs);
  `_table_floor_rows` still reads the floor rungs alone. The test nit pins `_request_ladder` for
  ('first','first_hold') and ('last',). Earlier forms of the same commit: 792fc47a7c2d, dc7702ded9e9.
  Land branch: ttp/t1560-land-flash-15-s-from-text-on-its-own-run-land, in tt-project/worktrees/t1560-land.
  The commit was made with SKIP=check-models-do-not-import-tests: that pre-commit hook fails on ltx-rt itself
  (models/tt_dit/tools/diffvae_bench.py:756, not in this diff); every other hook passed.
- CPU tests on 8cf1c0d10456 against build 16490d010193: test_flash_minimax_h3.py 38 passed (Flash default ladder
  gains 77824, 109568, 113664; with MINIMAX_H3_AGMM_TABLE_FLOOR=0 and for the base and Turbo pipelines the tuple
  is the one given; release restores the ladder). With origin/ltx-rt's pipeline files the head's test fails
  (`At index 25 diff: 111616 != 109568`): the test sees the change.
- ttp checks --target origin/ltx-rt: 4 checks passed on 8cf1c0d10456 at 21:29 EST (run 5946 checks.log; the Flash
  file's 38 tests passed on the spill host).
- Review lane (opus subagent) on 8cf1c0d10456: pass, one nit left as it is (the test's name says table-floor
  rungs and now also pins the text rung); run 5946 ponytail.json.
- Drivers in tt-project/t1560/ (project root, committed with tp-commit): blx04-submit.sh, run1560.sh, chain1560.sh,
  bytes1560.py, go1560.sh. None names a head: go1560.sh reads the land worktree's HEAD and makes its tree copy.
- Gap table: fasth3-rows-owners.json has no row for this cell (12 rows, none of Flash): no fasth3-gap-row.
- Obligation o569: progress recorded; the receipt is owed after the landing.

## Open waits
- Shared build key f1d42f712847 (/home/smarton/fasth3/data/builds/f1d42f712847; also the key of 8cf1c0d10456).
  Third try runs since 21:46 EST (see the state lines above; build log
  /home/smarton/fasth3/data/builds/f1d42f712847.log). Finished marker: .fh-build-ok.
  If it ends without the marker again: read the first `FAILED:` / `fatal` line of the log before restarting
  (go1560.sh exits 4 and prints the build command).
- blx04 hold (coordinator updates 21:07, 21:15 and 21:21 EST): no device job until `fasth3-box-health blx04` passes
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

## Numbers for the hand-off (coordinator's update of 21:20 EST, point 2)
- Say which head each time is from: 26.13 s ON against 28.01 s OFF a clip on the head task 1526 tested (gain
  1.874 s); the per-seed means of the exact-head run go beside them (RESULT-1560.txt), with the dense time spread
  0.202 s. Author's table 24.58 s: 1.55 s left.
- Subject consistency: ON is below OFF in 5 of 6 seeds (mean -0.007); -0.0079 (scene mo) and -0.0060 (scene sc1)
  on three-seed means against dense spreads of 0.0005 and 0.0010. The miss was told to the user.
- The exact-head run must show the 15 s text ON clip byte-identical to the measured clip, else nothing lands.
