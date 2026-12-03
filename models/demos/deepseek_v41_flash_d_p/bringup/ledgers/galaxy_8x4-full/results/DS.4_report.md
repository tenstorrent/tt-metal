# DS.4: the ds41 op folder, B6 + B7 (the MoE, the rule-21 ports, close)

The tree this started from is `5773b543f62` (DS.3). The bar was bit identity.

| check | result |
|---|---|
| test_cross_branch 5120 vs bt_cc1_5120 (after the MoE move, before the ports) | 0 of 91 entries differ |
| test_cross_branch 8192 vs bt_cc1_8192 (all of DS.4's code) | 0 of 91 entries differ |
| test_cross_branch 8192 CROSS_SKIP=decode vs bt_cc1_8192_decode (all of DS.4's code) | 0 of 140 entries differ |
| native ports vs their Python routes, op level, every chip (tests/test_ds4_native_ports.py) | 63 of 63 metrics 0 (mismatch, repeat, cache growth) |
| fork_scope --spec | 0 refusals (DS.3: 15) |
| model-level switch check, one 5120 chunk, Python vs native (tests/test_ds4_switch_parity.py) | 0 of 91 entries differ (84 ckv_bfp4 + 4 bfp_round calls) |
| gate DS.4 --check | PASS |

## B6: the MoE

- `ttnn/ttnn/bringup/moe_block_ttnn` -> `ttnn/ttnn/bringup/ds41/moe_block` (`fork_op.py --from ... --model ds41 --name
  moe_block`), bound as the submodule `ttnn.bringup.ds41.moe_block`. The legacy folder and its bind in
  bringup_nanobind.cpp are deleted. 40,596 lines before, 40,352 after (the README / CHANGELOG were rewritten; the code
  is the same plus the pinned-limit binding below). Nothing is cleaned out of the ops: DS.1 row 19 found every delta
  reached by DS41.
- fork_op's nesting rewrote `tt::tt_metal` / `tt::tt_metal::distributed` (48 MeshDevice uses) and registered a
  `ds41::detail::bind_flat_routed_expert` that does not exist. Both fixed by hand (DS41-477).
- The forks DS.1 lists beside the block (dispatch, combine, moe_ag, moe_grouped_topk, flat_routed_expert,
  unified_routed_expert_ffn): the block's C++ calls none of them. It has its own sparse_dispatch_2d,
  routed_experts_combine and flat_routed_expert. DS41 calls none of them either. They stay for the other models
  (glm53, xing40, hy4, mimo). DS41 used only `flat_routed_expert_ttnn`'s Python `bank_major.pinned_upload`. Its part is
  copied: `ttnn/ttnn/bringup/ds41/host/expert_upload.py` (the limit raise and restore; DS41 never fills the
  PinnedStager) plus `pinned_memory_limit` / `set_pinned_memory_limit` in the ds41 moe_block module
  (common/pinned_limit.cpp, from flat_pinned.cpp).
- Python weight prep: `flat_routed_expert/flat_routed_expert_weights.py` -> `ttnn/ttnn/bringup/ds41/host/moe_weights.py`.
  A Python file inside a C++ op folder would shadow the submodule (DS41-474). The adapter and grouped_matmul's bank
  (host/gmm_bank.py) import it from there.
- The Python block (owner: moved, no copy left): `git mv models/demos/moe_block/tt/moe_block.py ->
  models/demos/deepseek_v41_flash_d_p/tt/moe_block/moe_block.py`. MoEBlock calls `ttnn.bringup.ds41.moe_block`
  directly, so the run-time swap of `ttnn.experimental.moe_block` (`moe_block_v2_adapter._fork_ops`, `_ForkMoEBlock`) is
  gone. Its tests moved to `tests/moe_block/` (skew, noc1 traffic, posted fence, the DRAM mix perf, their kernels).
- Deleted:
  - `models/demos/moe_block/tt/flat_gather.py` and its test. DS41 never called it, and it is a generic_op program.
  - `tests/test_moe_block_ffn_packing.py` and `models/demos/deepseek_v3_d_p/tt/kimi_k3/moe_block_ffn.py` (owner: Marko's
    stack, unused). The grep found no other importer outside DS41.
- The fork's own test tests/test_shared_scatter_columns.py moved to the model's tests/moe_block/. The fork folder's name
  is the op's nanobind submodule (`ttnn.bringup.ds41.moe_block`), so `<folder>/tests` cannot be imported as a package.
  The first gate run's test_tree_imports showed this: tree_import_errors 1.
- test_p17_moe_block_fork runs main's block on the fork. It needs the swap, so it now keeps its own `_fork_ops`
  (test only).
- Weight cache (DS.1 gotcha 4): the keys are `<prefix>.moe_blk.<packing key>` from the plan's facts. The cross-branch
  runs loaded every layer's routed weights from the cache: 80 loaded, 0 rebuilt (resident accounting).

## The rule-21 ports (owner decision 2)

The four programs are native C++ device operations now. Each uses the same kernels, compile-time args, defines, CBs,
cores and runtime args as its Python route. Hand ports: native_migrate runs a multi-hour device flow per op in a
separate checkout. These programs are small, and the NC.5 / NC.3 ports of the same families (ckv_bfp4_rows,
layer_send) were the template.

| program | native op | Python route removed |
|---|---|---|
| ckv_bfp4 | `ttnn.bringup.ds41.ckv_bfp4` (ds41/bfp_pack, device/ckv_bfp4_device_operation.cpp) | bfp_pack/ckv_bfp4.py `program`, `ckv_bfp4`; options `prepared` (retired) and `dynamic_row0` (no caller) |
| bfp_round | `ttnn.bringup.ds41.bfp_round` (ds41/bfp_pack, device/bfp_round_device_operation.cpp) | `round_program`, `bfp_round` |
| TailSend | `ttnn.bringup.ds41.layer_send` kind TAIL (tail_send.cpp) | tt/tail_send.py `_KERNEL`, `_build` (the class now makes a plan per (a, pieces)) |
| ChipRows | `ttnn.bringup.ds41.layer_send` kind CHIP_ROWS (chip_rows.cpp) | tt/packed_glued.py `_ROWS_KERNEL`, `ChipRows._build` |

- The program cache keys the structure. row0 / page0, the table offset, the byte count and every buffer address are
  runtime args, so a call at a new row or buffer builds no program. Cache growth on a repeat at new buffers was 0 in
  every case.
- Core map (rule 18): every one is data movement, plus the bfp_pack ops' SFPU-round compute kernel. None runs a matmul.
  - ckv_bfp4: min(bands, grid) cores.
  - bfp_round: min(tiles, grid) cores. Both stay inside max_grid.
  - TAIL: core (g, 0) for each route group of a chip.
  - CHIP_ROWS: the 11 x 8 copy rectangle.
- Op-level parity (tests/test_ds4_native_ports.py, resident runner, mesh only). The Python routes are the pre-DS.4
  code, kept for this test only in tests/ds4_python_routes.py. Every case was compared on all 32 chips, byte for byte:
  - ckv_bfp4, 7 cases: bfp4 records of 160 / 1280 / 2560 rows, rounded, compact, row0 96 / 128; bfp8 window blocks of
    160 / 5120 rows, prefix.
  - bfp_round, 4 cases: bfp4 query, bfp8 keys new and in place at row 256, compact in place.
  - TAIL, 6 cases: the streams (bf16, 16384 wide) and pre (fp32, 24 wide) tail rows of a 5120 chunk at (a, n) =
    (4992, 128), (5024, 96), (4128, 64).
  - CHIP_ROWS, 4 cases: uint32 row blocks, a bf16 row prefix, TILE bf16 / bfloat4_b.
  - Result: mismatch 0, repeat 0, cache growth 0 for all 63 metrics.
- tests/packed/test_glued_ops.py (ChipRows bit-exact against the host) passes on the native kind.
  test_glued_region_lists_cpu in the same file fails at tt/packed_glued.py:154 ("chip-aligned lanes only"). That is a
  CPU check of GluedGeo, code DS.4 did not touch.
- The Python TailSend route failed on a second (a, n) pattern with another piece count (DS41-478). The native kind does
  not have this failure.
- Model-level switch check: see "Switch check" below.

## get_neighbor_eth_directions (owner decision 3)

`ttnn.bringup.ds41.get_neighbor_eth_directions` is bound in ds41/namespace_nanobind.cpp. tt/mesh_plan.py calls it, and
DS41 calls no `ttnn.get_neighbor_eth_directions` any more. The core binding in ttnn-nanobind/fabric.cpp is **not**
removed, for two reasons:
1. `ttnn/ttnn/__init__.py:170` imports it, and that file is outside this task's paths.
2. glm53's legacy planner `fabric_reduce_scatter_ttnn/fabric_all_gather_py.py:729` calls it (F327: no edit there).

Owner: to leave ttnn core as on main, a task whose paths include ttnn/ttnn/__init__.py must drop line 170 and the
fabric.cpp binding, and glm53's planner must change to its own copy.

## Host helpers (decision 4)

`ttnn/ttnn/bringup/ds41/host/` holds gmm, gmm_bank, moe_weights and expert_upload. DS41's Python block is in
the model's tt/ (tt/moe_block).

## B7 close

- INDEX.md: the ds41 moe_block entry (filled in); the legacy moe_block entry removed; the bfp_pack and layer_send
  entries updated; the retired-forks lines point at ds41/moe_block.
- REMOVED.md: 6 rows. bringup/repo_map.md: 5 rows updated, 1 added.
- READMEs and CHANGELOGs: ds41/moe_block (with the legacy history), ds41/bfp_pack, ds41/layer_send.
- fork_scope 0. The last 9 refusals were model test tools that walked `ttnn.bringup` to wrap ops: fresh_common,
  test_glued_dynamic_probe, test_core_audit, test_gr1_region_map and test_pk82_seg_profile. They wrapped no DS41 op
  since DS.2 / DS.3 and now walk `ttnn.bringup.ds41`.
- fork_calls.json was not captured again (not in this task; DS41-476 stands for DS.Z).

## Tests run (DS41 shapes; no fork regression suites, owner)

- Resident runner:
  - test_ds4_native_ports: PASS.
  - test_glued_ops device test: PASS.
  - test_p17_moe_block_fork: PASS (block vs the fp32 host reference PCC 0.99419 at 2048, 0.99415 at 8192; 5 / 5 repeats
    identical).
  - test_moe_head_scatter_columns: PASS (PCC 0.999574 / 0.999560 / 0.999556, moved rows 0 with the option, as P1.3).
  - test_ds4_switch_parity: PASS (see "Switch check").
- The bfp_pack fork unit tests use the single-device `device` fixture, so they were not run on this Galaxy (rule 19).
  Their prepared / dynamic_row0 cases were removed with those options, and the refusals expect TT_FATAL's RuntimeError.

## Switch check (model level, one chunk, Python vs native)

tests/test_ds4_switch_parity.py ran on the resident runner with the model loaded at CKV_FORMAT=bfp4_rows,
WINDOW_KV_FORMAT=bfp8_blocks, STATIC_TABLES=on and INDEX_K_SOURCE=private. It ran one 5120 chunk at position 0,
40 layers:
- once with the Python routes put in place of ttnn.bringup.ds41.ckv_bfp4 / bfp_round
- once with the native ops

Each run made 84 ckv_bfp4 and 4 bfp_round calls. **0 of 91 entries differ** (every layer output, the final hidden
state, every served record).

Not run at model level:
- DECODER_SKIP=replay128 (TailSend): it needs the decoder tail model.
- PACKED_GLUED_DYNAMIC=off (ChipRows): it needs the packed 8192 path.

Both are covered by the op-level parity at the model's shapes, every chip. They are left for DS.Z, or for a task the
owner names.

## Gate (DS.4 --check, final code, after the hooks)

`gate DS.4 --check`: **PASS** (384 s).

| metric | value |
|---|---|
| determinism_max_abs_diff | 0.0 |
| cross_branch_mismatch_5120 (vs bt_cc1_5120) | 0 of 91 |
| cross_branch_repeat_mismatch_5120 | 0 |
| tree_import_errors | 0 |

The first gate run failed only on tree_import_errors 1 (the fork test above). DS.4 opened the device 5 times: 2
safe-runner processes and 3 resident-runner restarts after the C++ builds and the switch configuration.
