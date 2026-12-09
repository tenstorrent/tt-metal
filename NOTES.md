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

## Device arms (design, 2026-12-08 22:52 EST, after compaction 5; nothing submitted yet)
Reuse task 1526's data root /home/smarton/fasth3/data/t1526 (trees, jit, out/<label>), driver t1526/drive_flash1526.py,
cases1526.json. One label = one broker job = one model load, <= 600 s, resumable (up to 3 jobs an arm).
- A  flashon-b1574  at base 14036f3c9c2f (as served): 2a text w+44,42,43; 2d first kf w+44,42,43; base clips of
  unchanged cells ex4s-n243-f6-e-s44, mos-n124-f6-t-s44, ex4s-n124-f6-a-s44.
- B  flashld-t1574  at base (flag 0 + T1488_LADDER=73728,75776): 2b + 2e (same 8 tokens).
- C1 flashon-h1574t at H1 874dfa315fee: 2c text w+44,42,43 + unchanged ex4s-n243-f6-a-s44, ex4s-n243-f6-e-s44, mos-n124-f6-t-s44.
- C2 flashon-h1574k at H2 6e2c4d83a5d3: 2f first kf w+44,42,43 + mos-n243-f6-t-s44 + unchanged e-s44, mos-n124, ex4-n124-a.
- S  flashld-s1574  at base (flag 0 + T1488_LADDER=74752,76288): spread arm (DENSE2) for both cells, last.
Text tokens: wmos-n243-f6-t-s44, mos-n243-f6-t-s{44,42,43}. First kf: wex4s-n243-f6-a-s44, ex4s-n243-f6-a-s{44,42,43}.
Jobs: 5-7 of at most 600 s; about 36 box-minutes expected, at most 70.
Bytes table (bytes1574.py over post1526's PAIRS): 2c vs 2b, 2f vs 2e per seed (expect SAME); unchanged cells at H1/H2
vs A; text s44 at H2 vs H1.
Templates: tt-project/t1560/{blx04-submit.sh,run1560.sh,chain1560.sh,go1560.sh,bytes1560.py}, t1526/mktree1526.sh.

## Exact next step
RULE addendum /home/smarton/fasth3/private/flash/RULE-port-add-1574.txt; write tt-project/t1574/ drivers in the project
root (sed copies of t1560's), check modes + killscan + device-lint, tp-commit; ttp note job count; box health; if paused
hand off waiting (retry_when fasth3-box-health blx04; next_step bash tt-project/t1574/go1574.sh from a worker run, then
wait on tt-project/t1574/chain1574.done).
