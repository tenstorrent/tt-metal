# ttnn.bringup.ds41.moe_block

Made for and tested with deepseek_v41_flash_d_p only (no other model calls it; one that needs it copies it).

## Origin
moved from the legacy flat fork `ttnn/ttnn/bringup/moe_block_ttnn` (DS41 its only user; the legacy folder and its bind
deleted) @ `5773b543f62`. Moved by DS.4 (OWNER 2026-12-03: every custom op of DS41 in ttnn/ttnn/bringup/ds41). Nothing
of the code is cleaned out: DS41 reaches every delta (DS.1 row 19; `down_banks_nearest=True` and `MOE_HEAD_ORDER=source`
are setting choices that stay while the settings have them).

## What it does
The MoE block ops: a fork of main's MoE block ops (`ttnn.experimental.moe_block`, `ttnn/cpp/ttnn/operations/experimental/moe_block`, synced
to origin/main `df3639eede3` by deepseek_v41_flash_d_p P1.7, then main's #67451 / #68418 and the #67593 / #67595 parts by
MO.1 - origin/main `0ca592301f0` less #66116, then main's moe_block at `05a10441d31` (#68566 MoE head, #66734 /
#66282 parts) by MO.2): moe_head (x gather, shared expert, router, routing exchange
+ combine planner, dispatch prep), sparse_dispatch_2d, routed_experts_combine (flat routed experts + L1-accumulate
combine in one program), moe_tail, moe_block_plan / moe_block_arena_spec, MoEBlockResources. The source's README files in
each op folder describe the ops; this fork adds only the deltas below (CHANGELOG.md's last entry: the delta table).

## Consider it instead of
`ttnn.experimental.moe_block` when a model needs one of the options below.

## Options and deltas
- Rows at any fabric payload: main's #68418 since MO.1 (the fork's own split rows retired). DeepSeek-V4.1 opens at
  6208 B: its 10240 B rows go as 2 pieces of 5120 B. Since MO.2 the router logits go in whole 6208 B payloads too
  (main's #68566; the fork's former fp32-tile payload check is retired).
- `FlatLayoutOptions.weights_nk` (False): routed weights laid out from [N, K] matrices, transposed back in the matmuls.
- `FlatLayoutOptions.x_min_piece_bytes` (0): the flat expert's x snake pieces of at least N bytes (main's choices
  filtered by size). Since #67451 (x a row pass's rows at a time, a piece a row tile) a no-op at DeepSeek-V4.1's shapes:
  both values pick 1 piece of 8704 B (MO.1).
- `FlatLayoutOptions.down_banks_nearest` (False): main #67450's nearest-bank down-weight layout; False = the layout before
  #67450 (core d's block k in bank (d + k) % banks), so weight caches packed before stay valid.
- `MoEBlockConfig.shared_scatter_columns` (False) and `router_canonical_sum` (False): the head's shared expert reduced by
  columns and the router's TP logits summed in chip order: a token row's bits independent of its TP chip. With
  shared_scatter_columns the head does not defer its relay finishes (main's #68566 ReduceScatterPlan
  defer_relay_finishes stays on for the rows scatter): measured +9 % moe_head with them on the columns scatter (MO.2).
- `MoEBlockConfig.shared_owner_tail` (False): with shared_scatter_columns, moe_tail's owner-rows tail - the shared
  expert's column blocks moved to their owner chips inside the tail while y_own is tilized, out = tilize(y_own) + the
  owner rows (no separate TP all-to-all; bit-identical to all_to_all + to_layout + add). moe_tail/README.md.
- common/mesh_chip_exchange: a single-host stand-in for main #66944's mesh chip exchange (not in this tree's main).
- No core cap: main's plans keep the matmul cores within 110 a chip on a Galaxy (rule 18 of 2026-12-01); the fork's
  former set_max_grid is gone.

## Measured
deepseek_v41_flash_d_p P1.7 (8x4, 6208 B payload): the block vs its fp32 host reference PCC 0.9942 at chunk 2048 / 5120 /
8192, repeats bit-identical; x_min_piece_bytes 8192 -10..-15 % of the flat op at 256-1024 tokens an expert; head options
0 rows moved across TP chips differ. MO.1 (main's #67451 / #68418): the same PCCs, repeats bit-identical; the flat op
-0.7 / -5.6 / -6.8 / -6.4 % at 64 / 256 / 512 / 1024 tokens an expert (12 experts a chip) vs P1.7. MO.2 (main's #68566
head): moe_head at 8192 tokens 0.286 -> 0.273 ms (rows scatter, single requests) and 0.264 -> 0.262 ms (columns scatter
+ canonical sum, packed chunks), outputs bit-identical (tests/perf/test_mo2_head_probe.py). Before: MOE_PORT (2026-11-18), /data/dnijemcevic/bringup/handoff_20261118/moe_port_report.md.

## Limits
Galaxy 8x4 (Blackhole) with DeepSeek-V4.1 dims only; main's own op tests were not run on the fork (Phase 1 rule: no fork
regression suites on the 8x4). One host a mesh (mesh_chip_exchange stand-in).

- `pinned_memory_limit` / `set_pinned_memory_limit` (DS.4, from flat_routed_expert_ttnn/device/flat_pinned.cpp): tt-metal's
  pinned host memory limit, raised around the routed-expert upload (ttnn/ttnn/bringup/ds41/host/expert_upload.py).

## How to call
models/demos/deepseek_v41_flash_d_p/tt/moe_block_v2_adapter.py: the model's own Python block
(models/demos/deepseek_v41_flash_d_p/tt/moe_block/moe_block.py, MoEBlock, which calls `ttnn.bringup.ds41.moe_block`
directly) and the ops' Python weight prep `ttnn.bringup.ds41.host.moe_weights` (was flat_routed_expert/flat_routed_expert_weights.py).

## Used by
deepseek_v41_flash_d_p only (MOE_BLOCK_SRC=block; moved into ttnn/ttnn/bringup/ds41 by DS.4)

## History
CHANGELOG.md
