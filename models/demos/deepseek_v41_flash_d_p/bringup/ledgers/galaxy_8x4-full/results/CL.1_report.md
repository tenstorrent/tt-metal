# CL.1: cleanup on both branches (one MoE path, no prepared program, main's generic_op)

Owner task (2026-12-01): cleanup only, no behaviour change and no perf work, on dnijemcevic/model_bringup_batching
(this checkout, not committed: the orchestrator commits) and dnijemcevic/model_bringup (worktree
/scratch/$USER/cl1/tt-metal, committed as 0b09a80c16f, worktree removed afterwards). The only MoE path left is
MOE_IMPL=block + MOE_BLOCK_SRC=block.

## Answer

- **Bit-identical on both branches.**
  - Batching, 8192, layers 0-24 (every block kind, each a MoE layer): 0 of 273 entries differ from the start commit
    fbdbe16a32d (one single chunk at history 40960 plus one glued 4 x 2048 packed chunk with the packed gate's
    switches). Repeat mismatch is 0.
  - model_bringup, single 5120 chunk: 0 of 61 entries differ from 9bc9342fefc. Repeat mismatch is 0.
  - model_bringup cross-branch record mb_cl1_5120 (at 0b09a80c16f) vs mb_p9_5120: 0 of 91 entries differ, repeat 0.
  - model_bringup cold no-rebuild at 5120: PASS, 0 program builds after warm-up.
- **The routed-weight cache hits on both branches:** 25 of 25 MoE layers, 0 misses, the same bytes (size and sha256 of
  the first and last MiB) as before. Nothing was rebuilt or renamed; /data is read-only.
- **Every module imports.** Batching: 1693 modules, 0 errors. model_bringup: 1607 modules, 0 errors. Both have 18
  missing third-party packages, listed and not counted.
- **Code references left: 0.**
  - Batching working tree: prepared_program 0, dead MoE 0.
  - model_bringup tip 0b09a80c16f: prepared_program 0, dead MoE 0.
  - Only code lines count. Comments, docs, CHANGELOGs, ledgers and lines main itself owns do not count.
  - models/demos/common (the framework, outside this task's paths) is listed and not counted.

## 1. Removed (git diff --stat totals)

| | batching (working tree vs fbdbe16a32d) | model_bringup (0b09a80c16f vs 9bc9342fefc) |
|---|---|---|
| total | 392 files, +1665 / -84019 | 387 files, +1727 / -84126 |
| deleted files | 315 | 318 (+ ttnn/ttnn/bringup/prepared_program, 3 files / 135 lines) |

Deleted per directory (files / lines; the same on both branches within a few lines):

| directory | files | lines |
|---|---|---|
| ttnn/ttnn/bringup/moe_block_main_ttnn (ttnn.bringup.moe_block_main) | 181 | 31577 |
| ttnn/ttnn/bringup/combine_rf | 35 | 16710 |
| models/demos/moe_block/tt (the carried block's Python ops: fused_head, head_plan, prep_stream, router_stream, routing_stream, se_engine3, se_rs, tail_a2a, tail_engine, x_gather3) | 10 | 9916 |
| models/demos/moe_block/tests | 36 | 8706 |
| models/demos/deepseek_v41_flash_d_p/tt (router, weighted_combine, shared_expert, moe_add, moe_block_adapter, moe_block_main_adapter, prepared_tail, perf_* of those paths) | 14 | 3949 |
| models/demos/moe_block/moe_block.py | 1 | 1983 |
| models/demos/moe_block_main (tests, tt, README, `__init__`) | 17 | 3362 |
| models/demos/deepseek_v3_d_p/tt/moe/tt_k3_token_split_moe.py | 1 | 1685 |
| models/demos/deepseek_v41_flash_d_p/tests | 9 | 1510 |
| ttnn/ttnn/bringup/flat_routed_expert_ttnn (weighted_case, with_program / hot-expert / closeout tests) | 4 | 1082 |
| models/demos/deepseek_v3_d_p/tests (kimi_k3 test_moe_layer_bench, test_host_micro) | 2 | 622 |
| ttnn/cpp/ttnn/operations/generic (generic_op_spec_factory, freeze_program_hashes_nanobind) | 4 | 134 |
| models/demos/deepseek_v41_flash_d_p/tools | 1 | 125 |

Also removed:

- 13 settings: ROUTER_IMPL, COMBINE_ACC, COMBINE_PLANNER, EXPERTS_SUM, EXPERTS_LAYOUT, EXPERTS_PREFETCH,
  EXPERTS_PROGRAM_KEY, EXPERTS_XG_PINNED, SE_PACK_PRECISE, MOE_TAIL, MESH_PROGRAMS, TAIL_A2A_PREPARED, PREPARED_ALL.
- The values flat / carried / main of MOE_IMPL / MOE_HEAD / MOE_BLOCK_SRC.
- The hybrid model's flat step modules (bringup/hooks.py DEVICE_STEPS).
- host_alloc's block-MoE arena.
- The ttnn.bringup.moe_block_main binding.
- freeze_program_hashes and compute_program_spec_hash, both the ttnn.* aliases and this branch's binding.
  Main's `ttnn.experimental.compute_program_spec_hash` stays.
- The prepare_program / run_prepared tombstones.

Moved first, unchanged (A)(a):

- `mesh_plan` / `route` from combine_rf go to models/demos/deepseek_v41_flash_d_p/tt/mesh_plan.py. Their users are
  owned_gather, packed_glued, engram_device, snapshot_send, tail_send, window_send and gather_engine.
- `persist_l1` goes to flat_routed_expert_ttnn/persist_l1.py.
- The Ethernet / NoC maps that matmul_reduce_scatter read from the deleted fag.py go to
  ttnn/ttnn/operations/matmul_reduce_scatter/eth_maps.py.

## 2. Kept, and why

| kept | who needs it |
|---|---|
| ttnn.bringup.moe_ag | glm53_flash_d_p tt/experts_ag.py (the brief's grep said no other user; it has one) |
| ttnn.bringup.unified_routed_expert_ffn | glm53_flash_d_p, gemma4_a4b, hy4, mimo, xing40 |
| deepseek_v3_d_p tt/moe_block/flat_gather.py | kimi_k3 moe_block_ffn |
| dispatch, combine, offset_cumsum, prepare_chunk_recurrence, flat_routed_expert_ttnn | the brief's keep list (other models). DS41's use of flat_routed_expert_ttnn is gone. |
| stock edit: moe_grouped_topk `fp32_selection` (10 files, +101 / -17 vs main) | glm53_flash_d_p tt/router.py:99 (`fp32_selection=True`). DS41's default and packed paths do not call it. Op check below. |

Reverted to main d8954a394ca:

- ttnn/cpp/ttnn/operations/generic: the ProgramSpec form (spec_overload, generic_op_spec_factory) and the
  one-element io_tensors relaxation.
- freeze_program_hashes.
- fusion_dispatch_op_device_operation.cpp.
- The callers now use main's API:
  - toy_spec_mul, toy_spec_mcast, toy_spec_single_tensor and toy_variance call
    `ttnn.experimental.generic_op(io, spec, run_args)` with `run_args.tensor_args` (main #63251).
  - Two tests pass their one buffer twice to `ttnn.generic_op` (main wants an input and the output; DS41-449):
    fabric_reduce_scatter_ttnn tests/unit/test_fabric_all_gather_py.py and DS41 tests/native/test_native_p18.py.
- None of these callers runs on the default or packed path, so the layer identity has no generic_op op check.

Routed-weight cache alias (A)(b):

- On 8x4 bfp4_mse the block already read its own `<expert cache>.moe_blk.d6c46dc980bc.{w_gu,w_d}.tensorbin`. That
  name is the legacy key (`_LEGACY_KEYS`) of the packing key pe43c82f09b5.
- The deleted main block's `.moe_main.79cf38c77b96` files are byte-identical. `TtMoEBlockV2Layer.cache_candidates`
  now also reads them through `_MAIN_ALIAS = {"pe43c82f09b5": "79cf38c77b96"}`, read-only, counted in
  `ROUTED_CACHE_STATS`. So a box that only has the main block's files does not rebuild.
- Measured: 25 hits, 0 misses on both branches. The files resolved and their bytes equal the baseline's.

## 3. Checks (numbers)

| check | batching | model_bringup |
|---|---|---|
| test_tree_imports: modules / errors | 1693 / 0 | 1607 / 0 |
| prepared_program_refs (code lines) | 0 (working tree) | 0 (tip 0b09a80c16f) |
| dead_moe_refs (code lines) | 0 (working tree) | 0 (tip 0b09a80c16f) |
| layer identity: mismatch / compared | 0 / 273 (8192: single + packed 4x2k) | 0 / 61 (single 5120) |
| layer identity: repeat mismatch | 0 | 0 |
| routed-weight cache misses (hits) | 0 (25) | 0 (25) |
| topk op check (fp32_selection off / on: set mismatches vs float64 over 256 rows, deterministic) | 0 / 0, yes | 0 / 0, yes |
| cross-branch: mismatch / compared, repeat | bt_cl1_8192 vs final_bt_8192 (40 layers): 0 / 91, repeat 0 | mb_cl1_5120 (0b09a80c16f) vs mb_p9_5120: 0 / 91, repeat 0 |
| no-rebuild (cold) | every packed / single path PASS, 0 program builds after warm-up | single5120: PASS, 0 builds; on vs off max abs diff 0.0 |

Gate `CL.1 --check`: PASS. All thresholds held; determinism_max_abs_diff 0.0. The gate allows one model load per gate
(spec tests.one_load), so the batching identity unit runs layers 0-24 on the gate's 40-layer model. It gives the same
273 entries, 0 differing: each workload runs the layer list it is given, and DECODER_SKIP=decode does not depend on
the decoder count.

## 4. Host RAM per device open

Measured with free -g, used / available, before and after each open.

- model_bringup runs: direct scripts/run_safe_pytest.sh from the worktree, as the brief says. The resident was asked
  to yield first, because the worktree's runner does not see its holder file.
- Batching runs: through the resident (its own accounting is in requests.jsonl).

| run (model_bringup worktree) | before: used / avail | after: used / avail | rc |
|---|---|---|---|
| layer identity BEFORE (9bc9342fefc, 25 layers) | 99 / 271 GiB | 93 / 279 GiB | 0 |
| test_tree_imports (CPU, cards held) | 92 / 279 | 92 / 279 | 1 (the tip was not committed yet: 60 / 396 refs on the old tip; working tree 1 line, fixed before the commit) |
| layer identity AFTER + cross-branch in one process (cross-branch refused: it needs the 40-layer model) | 92 / 279 | 93 / 278 | 1 (identity PASSED: 0 / 61) |
| cross-branch (40 layers) | 93 / 278 | 94 / 277 | 0 |
| no-rebuild, cold | 94 / 277 | 93 / 278 | 0 |

There were five device opens. Host RAM did not grow by more than 1 GiB across any of them. The first open's 6 GiB
drop is the resident yielding its model.

## 5. Notes for the next step

- model_bringup runs in a worktree need these settings:
  - `PYTHONPATH=$WT:$WT/ttnn` and `TT_METAL_HOME=$WT`. Otherwise the venv's editable ttnn loads this checkout's
    _ttnn.so.
  - A resident yield before the run.
  - The wrapper /scratch/$USER/cl1/mb_run.sh does all of this.
- New known issues: DS41-447 (an import ran a study), DS41-448 (git grep option order), DS41-449 (main's generic_op
  needs at least 2 io tensors).
- OV-3: nothing is padded, duplicated or inflated. CL.1 only deletes and moves code.
