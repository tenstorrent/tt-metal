# DeepSeek-V4.1's MoE layer: Marko's MoE block (the only MoE path)

Since CL.1 (OWNER 2026-12-01) the model has ONE MoE path: settings `MOE_IMPL=block`, `MOE_HEAD=fused`,
`MOE_BLOCK_SRC=block`, each with that single value. The block is Marko Staletovic's MoE block as merged in his stack,
in this model's own copy (`tt/moe_block/moe_block.py` MoEBlock: moe_head, sparse 2D dispatch, routed experts + combine
in one program, moe_tail) on the model's fork of its ops, `ttnn.bringup.ds41.moe_block` (`ttnn/ttnn/bringup/ds41/moe_block`).
The model side is `tt/moe_block_v2_adapter.py` (its module docstring lists what is this model's).

Deleted in CL.1 (history in git, this file before CL.1 and `bringup/BREADCRUMBS*.md`): the flat steps (tt/router.py,
tt/experts.py's TtExperts + tt/weighted_combine.py, tt/shared_expert.py, tt/moe_add.py; `MOE_IMPL=flat`), the carried
block (`MOE_BLOCK_SRC=carried`: models/demos/moe_block's Python ops, tt/moe_block_adapter.py, the ops head / tail) and
the main block (`MOE_BLOCK_SRC=main`: models/demos/moe_block_main, ttnn.bringup.moe_block_main, tt/moe_block_main_adapter.py),
with their settings (ROUTER_IMPL, COMBINE_ACC, COMBINE_PLANNER, EXPERTS_SUM, EXPERTS_LAYOUT, EXPERTS_PREFETCH,
EXPERTS_PROGRAM_KEY, EXPERTS_XG_PINNED, SE_PACK_PRECISE, MOE_TAIL, MESH_PROGRAMS, TAIL_A2A_PREPARED, PREPARED_ALL).

## What runs

The block graph's step names do not change (reference/ds41_ref.py:block_steps). Per layer, after `ffn_norm`:

| step | device |
|---|---|
| router | no work (`Keep()`) |
| experts | **the whole MoE layer**: one `TtMoEBlockLayer` call (tt/moe_block_v2_adapter.py) -> `[S/SP, H/TP]` bf16 (OWN_ROWS: the chip's own rows `[S/(SP TP), H]`) |
| shared_expert | no work (`Keep()`) |
| moe_add | the layer's MoE output (`a`) |

The hybrid model (bringup/hooks.py `DEVICE_STEPS`) runs router / experts / shared_expert / moe_add on the CPU
reference: the flat step modules it swapped in are deleted, and the block is one call over the four steps. The block
is judged by the ladder, the contract and the walls.

## Decisions that still hold

- EXPERTS_PRECISION=glm only (owner decision D8, 2026-10-27): the routed experts at LoFi, bfp8 x / h.
- The combine: the int32 snap (q 2^-15, order-free to 65536; mstaletovic/moe-block-int32-snap a7c1a9d78c0).
- Fabric payload: MOE_BLOCK_SPLIT_ROWS=on opens the mesh at 6208 B (a token row in two packets), off at 10880 B
  (`fabric_payload()` in the adapter; bringup/hooks.py device_params and tt/runners/adapter.py read it).
- Routed weights in EXPERTS_IMPL's format, laid out `[N, K]` (weights_nk), cached as
  `<expert cache>.moe_blk.<packing key>.{w_gu,w_d}.tensorbin`; the pre-P1.7 name (`_LEGACY_KEYS`) and the deleted
  main block's `.moe_main.<key>` files of the same layout (`_MAIN_ALIAS`, read-only: the shared cache is at quota) are
  read when present (`TtMoEBlockLayer.cache_candidates`, hits / misses in `ROUTED_CACHE_STATS`).
- No core cap of its own: main's plans keep the matmul cores within 110 on the 12 x 10 grid (rule 18;
  tests/test_p17_moe_plan.py).
