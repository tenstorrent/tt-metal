# moe_block

The MoE block's prefill ops (`ttnn.experimental.moe_block`): token owners, 2D dispatch, flat experts + combine in
one program. A different algorithm from `deepseek_prefill/` (sparse 2D multi-hop unicast dispatch, L1 accumulate
combine, MoE head); the Python `MoEBlock` (models/demos/deepseek_v3_d_p/tt/moe_block) orchestrates them.

- `common/`: `MoEBlockConfig` / `MoEModelDims` / `MoEDtypes`, the shared host math (the fabric's first hop between
  every pair of chips, asked of the fabric; span tables, manifest layout, mesh plan, port LUTs, Ethernet-nearest port placement) and `MoEBlockResources`
  (the persistent words, placement and plans the ops share), `args_table` (the kernels' per-core args in per-chip
  DRAM tables, one program for the mesh, and the cache-hit writer that rewrites every address each call).
- `moe_head/`, `sparse_dispatch_2d/`, `flat_routed_expert/`, `routed_experts_combine/`, `moe_tail/`: one device op
  each (one program a chip); each has its own README.
- `per_core_routed_expert/`: the per-core MoE ops for many small experts - `per_core_routed_expert_moe` (each core
  runs whole experts, dealt on device from the counts), and the router (`moe_router`: exact fp32 logits, the routing
  packed in one tile tensor), row packing (`moe_pack_rows`), routing index (`moe_routing_index`) and combine
  (`moe_routed_combine`) around them, each also fused with the CCL next to it in a model (`..._all_gather`,
  `..._reduce_scatter`).
- `block/`: `moe_block_arena_spec`, the block's one L1 arena a call (the MoE head runs in it, then the routed
  experts + combine; both take `arena=`).

A forward (`models/demos/deepseek_v3_d_p/tt/moe_block/moe_block.py` `MoEBlock`): allocate the arena, `moe_head(..., arena=)`,
`sparse_dispatch_2d`, `routed_experts_combine(..., arena=)`, free the arena, `moe_tail`. `models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_smoke.py` runs it on the mock
Galaxy or an 8x4 Galaxy.
