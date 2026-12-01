# ttnn.bringup.moe_block (moe_block_ttnn)

## What it does
Fork of main's MoE block ops (`ttnn.experimental.moe_block`, `ttnn/cpp/ttnn/operations/experimental/moe_block`, synced
to origin/main `df3639eede3` by deepseek_v41_flash_d_p P1.7): moe_head (x gather, shared expert, router, routing exchange
+ combine planner, dispatch prep), sparse_dispatch_2d, routed_experts_combine (flat routed experts + L1-accumulate
combine in one program), moe_tail, moe_block_plan / moe_block_arena_spec, MoEBlockResources. The source's README files in
each op folder describe the ops; this fork adds only the deltas below (CHANGELOG.md's last entry: the delta table).

## Consider it instead of
`ttnn.experimental.moe_block` when a model needs one of the options below, or a fabric payload below a token row.

## Options and deltas
- Split rows (always on, no option): the dispatch and the combine send a token row as two fabric packets when the mesh's
  payload is below a row (+ its 32 B trailer); main refuses such a payload (tt-metal#64573: a smaller packet against the
  routers' 12 KB DRAM writes). DeepSeek-V4.1 opens at 6208 B (10240 B rows).
- `FlatLayoutOptions.weights_nk` (False): routed weights laid out from [N, K] matrices, transposed back in the matmuls.
- `FlatLayoutOptions.x_min_piece_bytes` (0): the flat expert's x snake pieces of at least N bytes.
- `FlatLayoutOptions.down_banks_nearest` (False): main #67450's nearest-bank down-weight layout; False = the layout before
  #67450 (core d's block k in bank (d + k) % banks), so weight caches packed before stay valid.
- `MoEBlockConfig.shared_scatter_columns` (False) and `router_canonical_sum` (False): the head's shared expert reduced by
  columns and the router's TP logits summed in chip order: a token row's bits independent of its TP chip.
- common/mesh_chip_exchange: a single-host stand-in for main #66944's mesh chip exchange (not in this tree's main).
- No core cap: main's plans keep the matmul cores within 110 a chip on a Galaxy (rule 18 of 2026-12-01); the fork's
  former set_max_grid is gone.

## Measured
deepseek_v41_flash_d_p P1.7 (8x4, 6208 B payload): the block vs its fp32 host reference PCC 0.9942 at chunk 2048 / 5120 /
8192, repeats bit-identical; x_min_piece_bytes 8192 -10..-15 % of the flat op at 256-1024 tokens an expert; head options
0 rows moved across TP chips differ. Before: MOE_PORT (2026-11-18), /data/dnijemcevic/bringup/handoff_20261118/moe_port_report.md.

## Limits
Galaxy 8x4 (Blackhole) with DeepSeek-V4.1 dims only; main's own op tests were not run on the fork (Phase 1 rule: no fork
regression suites on the 8x4). One host a mesh (mesh_chip_exchange stand-in).

## How to call
models/demos/deepseek_v41_flash_d_p/tt/moe_block_v2_adapter.py (MoEBlock on these ops, or the ops one by one).

## Used by
deepseek_v41_flash_d_p (MOE_BLOCK_SRC=block, MOE_PORT)

## History
CHANGELOG.md
