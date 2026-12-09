# Task 1574: Flash 10 s text and first keyframe at the author's padded lengths (73728, 75776)

State at 2026-12-08 22:40 EST (run 5966, after compaction 3).

## Done (read-only)
- Step 0: origin/ltx-rt tip 5c9369c8e26e; the Flash ladder has neither rung. Task 1560's 8cf1c0d1 and task 1561's
  f23fef0f8623 are not on ltx-rt.
- Packed length at 10 s (243 frames) 1344x768: 73386 + prompt tokens + 2024 per keyframe picture.
  Prompt tokens: mo 89, sc1 126, ex4 256. Text mo = 73475, first keyframe ex4 = 75666, first + last ex4 = 77690.
- Rung 73728 serves a 10 s 1344x768 text-alone request with a prompt of up to 342 tokens; longer keeps 76800.
- Rung 75776 serves a 10 s 1344x768 first-keyframe request with a prompt of up to 366 tokens; longer keeps 76800.
- MINIMAX_H3_AGMM_TABLE_FLOOR on or off picks the same fused-matmul blocks at 73728, 75776 and 76800 (CPU check of
  agmm_block_size), and neither rung has a floor row: arm 2c = arm 2b and 2f = 2e in programs (expect the same bytes).
- CPU env (no build of my own; eead2da1685c's dir is unfinished): B=/home/smarton/fasth3/data/builds/f1d42f712847,
  `TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib`, python of
  /home/smarton/fasth3/tt-metal/python_env, through `fasth3-cpu`, pytest under `ttp clip --`.
- blx04: `fasth3-box-health blx04` rc 1 (FastH3's blx04 resource is paused by the coordinator). Not worked around.

## Plan
1. Code (this branch): commit 1 text rung (FLASH_TEXT_RUNGS 73728, text-alone requests), commit 2 first-keyframe
   rung (FLASH_FIRST_RUNGS 75776, anchors exactly ("first",)); one CPU test each that fails without it. Same
   structure as task 1560's 8cf1c0d1 (`_own_rungs`, `_own_ladder_rungs`) so a rebase over it is easy.
2. RULE addendum /home/smarton/fasth3/private/flash/RULE-port-add-1574.txt before any clip.
3. Drivers in the project root tt-project/t1574/ (copies of t1560's: blx04-submit.sh, run1574.sh, chain1574.sh,
   go1574.sh), committed with tp-commit.
4. Device jobs (each <= 600 s, one model load, preemptable), about 5 jobs, at most 50 box-minutes:
   A flashoff (flag 0): 2a + 2d at 76800; B flashld (flag 0 + T1488_LADDER=73728,75776): 2b + 2e;
   C flashon at the exact head: 2c + 2f; S spread (flag 0 + T1488_LADDER=74752,76288); U unchanged cells seed 44.
   Text plan: wmos-n243-f6-t-s44,mos-n243-f6-t-s44,-s42,-s43. First keyframe: wex4s-n243-f6-a-s44, then 44, 42, 43.
5. Rows, pairs, VBench (fasth3-score), verdict by RULE-port-add-1526, landing per cell (ttp push), notes to sulphur.

## Code (2026-12-08 22:50 EST, after compaction 4)
- Land worktree tt-project/worktrees/t1574-land, branch ttp/t1574-flash-10-s-text-and-first-keyframe-at-th-land,
  base origin/ltx-rt tip 14036f3c9c2f (1560's and 1561's commits not on ltx-rt yet).
- H1 874dfa315fee: text rung 73728 (FLASH_TEXT_RUNGS; request without a keyframe; prompt <= 342 tokens).
  Its test fails on base: [76800, 76800, 76800, 76800] == [73728, 73728, 73728, 76800].
- H2 6e2c4d83a5d3 (on H1): first-keyframe rung 75776 (FLASH_FIRST_RUNGS; anchors exactly ("first",); prompt <= 366).
  Its test fails on H1: [76800, 76800, 76800] == [75776, 75776, 76800]. Flash test file: 42 passed at H2.
- Commits made with SKIP=check-models-do-not-import-tests: that hook scans the whole tree and fails on
  models/tt_dit/tools/diffvae_bench.py:756 (on ltx-rt since 2026-09-16, not my file). Say so in the hand-off.
- Test run: `source /tmp/t1574-env.sh` (W = land worktree, B = builds/f1d42f712847), fasth3-cpu + pytest
  models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py.

## Exact next step
ttp obligation progress o569; RULE addendum; drivers in the project root tt-project/t1574/ (from t1560's), tp-commit;
note the job count and box-minutes; `fasth3-box-health blx04`: still paused -> hand off waiting on it
(on_pass_cmd go1574.sh starts the chain detached).
