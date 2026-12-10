# Task 1685: kernel marks of the dense Flash attention op at 73,728 rows (10 s text), marked beside unmarked

State at 23:00 EST 12-09 (run 6487, 3rd compaction). Nothing submitted yet; 0 of 2 device jobs used.

## Found (read-only)
- Task 1501's marks build is intact on blx04: tree B `tt-project/worktrees/t1442-build` (HEAD 74d30a3909cd), root
  `/home/smarton/fasth3/data/t1496/root` (root.ok = B's HEAD), cache `/home/smarton/fasth3/data/t1496/jit_prof`.
  No tree build needed. B and that data folder are read-only for this task.
- compute_streaming.hpp is identical in B and ltx-rt 54bc1bd94258: the spec's line numbers apply. The pack block
  define is at B's ring_joint_sdpa_program_factory.cpp 2489-2490 (SDPA_MIN_BLOCKED_PACK_TILES, kernel-only use in
  `should_use_blocked_pack_width`); Python sets `min_blocked_pack_tiles=2` (models/tt_dit/blocks/attention.py:84).
- Plan token of the 10 s text clip: `mos-n243-f6-t-s44` (warm-up `wmos-n243-f6-t-s44`), `T1474_LADDER=fit512`
  pads it to 73,728 rows (confirm from the clip rows after the run).
- Task 1501 timings: cold root compile + 1 forward 213.6 s (job 087); warm 6 forwards "1 passed in 136.74s"
  (job 091); close about 29 s a forward of zone data. A block starts only with 150 s left of 570 s.

## Design
- Own data folder `/home/smarton/fasth3/data/t1685` (src, root, root.ok, jit_prof, tree copy, out, cwd, tmp);
  ledger entry needed when it is made.
- ONE private root for every arm. The marks switch rides on the pack define: Python value v >= 4096 means
  "marks on, real pack value v - 4096"; the header copy turns the macros on only then, and line ~41 of
  compute_streaming.hpp takes `% 4096`. So: marked arm = 4098, unmarked arm = 2, pack arm = another value (no marks).
  Each value compiles only the SDPA kernels cold. The driver copy overrides `min_blocked_pack_tiles` from
  `T1685_PACK_TILES` (wrapper around ttnn.SDPAProgramConfig). To check first: the host C++ does not use or
  validate the value beyond the define.
- New compute slots (12, header unchanged): 0 other (+ wait Q, mask/restore), 1 wait K, 2 max-pass tail
  (uninit, commit, pack, push), 3 wait V, 4 Q.K multiply, 5 exp and row sum, 6 max reduce rows, 7 set-up of the M4
  list (997, 1017-1025, 1089-1091, 1320-1322, 1472, 1506-1508), 8 V multiply, 9 rescale, 10 max-pass lead-in
  (hand-shake 1192, copy of the previous max, reduce init: X3), 11 out + reciprocal/normalize.
- Job 1 (warm-up, stop step 1): marked 4098 (whole root cold, about 215-230 s), unmarked 2, pack arm value.
  Job 2 (measure, all warm, 6 forwards each): marked, unmarked, pack arm. Marks' overhead = marked op - unmarked op.
- Reducer: reduce1496.py with the new slot names, the unmarked op from its ops CSV, idle by core group
  (46 cores with 4 units against 64 with 5 units a chip, all chips).

## Coordinator update 22:50 EST (acked)
1. FLASH-BEYOND.txt (private/flash-cuts): rows near 171 and 305 overstate; change to "pack-thread fold ended by
   RULE-1673.md, unpack variant untimed"; add one line on the unpack variant after my max-pass bucket is measured.
2. `ttp machines change edit 7072 --expires 2d`: done 22:55 EST ("edited #7072 blx04: t1187 ...").

## Next step
Check the host use of min_blocked_pack_tiles and the pack widths; write patch1685.py, run1685.sh, chain1685.sh,
blx04-submit.sh, drive copy, reduce1685.py; CPU fit proof (cc1496.py method) and `run1685.sh check`; device
preamble + lint; launch the warm-up chain detached; hand off `waiting`.

## State at 23:12 EST 12-09 (5th compaction; still nothing submitted, 0 of 2 jobs used)
Found since the design above:
- The host C++ only writes the pack value into the kernel define map (B's ring_joint_sdpa_program_factory.cpp
  2489-2490), so the 4096 switch works: v >= 4096 = marks on, real value v % 4096 (CS line 42 gets `% 4096`).
- Pack arm value: 64 (blocked pack off at every width; `should_use_blocked_pack_width` in
  sdpa_streaming_common.hpp 201 and 257). 2 is already the lowest threshold, so only a higher value differs.
  It runs last in each job (per-tile pack at width >= 8 is untried on Blackhole).
- Own tree copy needed (task 1496's is 254 M and the run script writes the driver into it):
  /home/smarton/fasth3/data/t1685/tree-a918af9bf47e; there models/tt_dit/blocks/attention.py line 84
  `min_blocked_pack_tiles=2` reads env T1685_PACK_TILES (4098 marked, 2 unmarked, 64 pack arm).
- New compute marks (lines of B): S(0) b997, S(7) a997, L(0) a1014, S(7) a1025, S(5) a1088, S(7) a1091,
  S(0) a1183, S(10) a311, S(6) a315, S(2) a1216, S(7) a1321, S(7) a1472, S(7) a1508; the rest as task 1496.
Next step: write t1496_prof.hpp copy, patch1685.py, setup1685.sh, run1685.sh, chain1685.sh, blx04-submit.sh;
CPU fit proof; lint; launch J1 (warm-ups: marked, unmarked, pack) detached; hand off `waiting`.
