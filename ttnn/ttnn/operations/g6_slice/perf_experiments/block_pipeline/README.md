# block_pipeline: per-core read/write overlap through block sizing (g6_slice, BH p150b, 110 cores, 1350 MHz)

Idea: size the blocks so read and write overlap on every core, not only on cores with more than 32 pages.

## Layout
- `exp/`: copy of the op with env knobs (read at call time, part of the plan-cache key):
  `BP_NB` / `BP_BLOCK` / `BP_FLOOR` / `BP_MAX` / `BP_DEPTH` / `BP_TRIDS` / `BP_NOFLUSH` / `BP_MEM` (generic block rule),
  `BP_RULE=l1` (+ `BP_L1_NB`, `BP_L1_FLOOR`, `BP_L1_SMALL`) = the recommended rule, `G6_CAP`, `G6_DEPTH`, `G6_TRIDS`,
  `G6_MAX_CORES` (used only to emulate more pages per core on L1 tensors). Knobs off = the real op (writer has one extra
  compile-time arg `NO_REUSE`, 0).
- `proposed/`: the real op with only the recommended rule applied; `proposed.diff` is the exact diff against HEAD.
- `run.sh <tag> <case>...` and `sweep.sh <tag> <ids>`: as the campaign scripts, with `--no-py-zones`, outputs under
  `results/`. `VARIANT=proposed` times `proposed/` instead of `exp/`; `SIDE=stock` (sweep) times stock ttnn.slice.
- `tools/analyze.py <tag>...`: per-id table of `results/sweep_<tag>.json`. It sits outside the package on purpose:
  `ttnn.operations` imports every module of every package under it.

## Recommended rule (L1-interleaved TILE programs only; DRAM, sharded and ROW_MAJOR unchanged)
- core_pages 2..3 (not col_realign / block_rows): one page per block, every block resident (depth = pages), trid ring
  over all blocks, writer drops its per-block flush (no slot is ever reused).
- core_pages >= 4: block = min(32, max(3, round(core_pages / 6))), CB depth 2, full barrier per block.

## Mechanism
On L1-interleaved, 110 cores each moving one single block all read at once, then all write at once; the L1 banks
congest (e12: 19 pages/core, 7.8 us, slower than 19 serialized page round trips at 6.4 us). About 6 blocks of 3+ pages
interleave reads and writes on every core (3.7 us). With fewer active cores (G6_MAX_CORES=27) the congestion is gone and
big blocks win again, which is why the block floor is 3 and the rule aims at ~6 blocks, not per-page granularity.
DRAM programs are bound by the chip's DRAM bandwidth (e917 ~80 % of it): every smaller-block variant measured mixed there.
