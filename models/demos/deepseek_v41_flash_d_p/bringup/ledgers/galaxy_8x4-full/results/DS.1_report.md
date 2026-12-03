# DS.1: the ds41 op folder, inventory and move plan

Report only: code reading at HEAD `951bfea5411`, no device, no code change. "Stock" means on origin/main @ `d20579bf5ff`
(merge base with this branch `d8954a394ca`). "Shipped" means the defaults of `tt/settings.py` (the 5120 chunk) plus the
packed 8192 switches of CC.1P's gate (`PACKED`, `PACKED_MOE`, `PACKED_GATHER_HIDE`, `PACKED_ATTN_ONECALL`,
`PACKED_HOST_FAST`, `PACKED_LANE_BALANCE`, `PACKED_LONG_HIDE`, `PACKED_GLUED`, `PACKED_GLUED_ONECALL`,
`PACKED_GLUED_DYNAMIC`, `POS_DYNAMIC`, `DECODER_SKIP=decode`).

## In short

- DeepSeek-V4.1 Flash calls into 20 custom op folders (the table below has one row per folder):
  - 12 flat C++ fork folders
  - the MoE block fork
  - 6 Python-wrapped ops
  - 1 Python helper of another fork

  Behind the Python wrappers are 9 native C++ ops that the branch added under `ttnn/cpp/ttnn/operations/`. The branch
  also added one nanobind binding the model calls (`get_neighbor_eth_directions`).
- 13 folders have no other user. They move into `ttnn/ttnn/bringup/ds41/` and the originals are deleted. 7 are also
  used by other models (glm53_flash_d_p, xing40_a4b_d_p, hy4_preview_d_p, mimo_v2_6_d_p*): DS41 copies what it uses
  and the originals stay.
- 3 things block the move today:
  1. The spec has no `forks: {namespace: ds41}`. The owner must set it, in the seed `bringup/spec.yaml` and in this
     ledger's spec.
  2. Six model functions pick a code path by searching an op's `__doc__` for an option name. After a rename these
     searches return False, and the model quietly switches path.
  3. Renaming `mhc_pre_xing` to `mhc_pre` changes how `tests/perf/test_core_audit.py` classifies the op.
- 2 rule findings for the owner:
  1. `ckv_bfp4` / `bfp_round` are still Python `generic_op` programs (rule 21). At the shipped settings nothing calls
     them; 4 switches can still reach them.
  2. The `get_neighbor_eth_directions` binding is not on main. It is a core binding, not an op.
- The move plan has 8 batches (B0-B7), smallest risk first. Each batch is one gated task, bit-identical against
  bt_cc1_5120 / bt_cc1_8192 / bt_cc1_8192_decode.

## How ttnn.bringup.ds41 registers (build)

- `ttnn/ttnn/bringup/fork_op.py --model ds41 ...` creates the folder with the first op (`ensure_namespace`, fork_op.py:469):
  `ds41/__init__.py` (the `PYTHON_OPS` of the namespace, a lazy `__getattr__`), `ds41/namespace_nanobind.cpp` (one
  `py_module` with a declaration and a call per fork) and `ds41/CMakeLists.txt` (globs `ds41/*/CMakeLists.txt`, target
  `ttnn_op_bringup_ds41_<folder>`, exports `BRINGUP_NAMESPACE_TARGETS`). It adds the submodule to
  `bringup_nanobind.cpp` (the `MODEL NAMESPACES` markers, `mod.def_submodule("ds41", ...)`), and the INDEX.md section.
  `ttnn/ttnn/bringup/CMakeLists.txt` already links namespace targets (`if(EXISTS .../namespace_nanobind.cpp)`).
  `ttnn/ttnn/__init__.py` `_attach_bringup_submodules` attaches `ttnn.bringup.ds41.*`, and `ttnn.bringup.__getattr__`
  imports the ds41 package for its Python ops. No change is needed outside `ttnn/ttnn/bringup` for the forks.
- The C++ namespaces of a copy move to `ttnn::operations::bringup::ds41::<op>`, and its `ttnn::prim` to
  `ttnn::prim::bringup::ds41` (fork_op.py `isolate_namespaces`). Two copies of the same op therefore link side by side.
- The 9 native ops under `ttnn/cpp/ttnn/operations/` register in `ttnn/cpp/ttnn-nanobind/__init__.cpp` (9 includes,
  9 `def_submodule` blocks) and in `ttnn/cpp/ttnn/operations/CMakeLists.txt` (9 `add_subdirectory`, 9 link lines, 9
  `TARGET_OBJECTS`). Moving one into ds41 uses `fork_op.py <ttnn/cpp/ttnn/operations/<op>> --model ds41`. The batch then
  deletes the source folder, its 3 registration lines, and `tests/ttnn/unit_tests/operations/<op>/`; those tests move
  into the fork's `tests/`. A batch that does this needs those paths in its task.
- Things that block a plain copy:
  - `_contract.py`. The nanobind exception translators of rms_norm / mhc_pre / mhc_post
    (`nb::module_::import_("ttnn.bringup._contract")`) and their Python import it. Copy it to `ds41/_contract.py` and
    point the copies' translators there.
  - `_testing/mesh.py`. fabric_reduce_scatter's tests import it; copy it to `ds41/_testing/`.
  - The shared kernel header `ckv_bfp4_ttnn/kernels/ckv_round_bfp4.hpp`, included by root path from 3 places: the
    rotary fork (`device/kernels/chain/compute_rope_chain.cpp:30`), the native unpack_fp8_rows
    (`ttnn/cpp/ttnn/operations/unpack_fp8_rows/device/kernels/unpack_fp8_rows_compute.cpp:21`), and ckv_bfp4's own
    kernels. Put one copy at `ds41/common/kernels/ckv_round_bfp4.hpp` (first batch that needs it), and point each
    copy there.
  - `grouped_matmul_ttnn/bank.py:32` imports `ttnn.bringup.moe_block_ttnn.flat_routed_expert.flat_routed_expert_weights`.
  - `tt/moe_block_v2_adapter.py:111` loads `bringup/moe_block_ttnn/flat_routed_expert/flat_routed_expert_weights.py` by
    file path.
- Python helpers need their own folder name. A folder that is a Python package must not take its op's name (skill
  bringup-fork-op section 2). Importing `ttnn.bringup.ds41.<op>.<module>` would set the package as the `<op>`
  attribute of `ttnn.bringup.ds41` and hide the C++ op. These helpers run on the model's path:
  - `grouped_matmul_ttnn.bank` / `supported` (attention.py:64-65)
  - `fabric_reduce_scatter_ttnn.prepare` and `fabric_all_gather_py._num_banks` (ccl.py:178, 200)
  - `flat_routed_expert_ttnn.bank_major.pinned_upload` (experts.py:169)
  - the MoE `flat_routed_expert_weights`

  Proposal: one helper package `ttnn/ttnn/bringup/ds41/host/` (`gmm_bank.py`, `fabric_plan.py`, `expert_upload.py`,
  `moe_weights.py`). The op folders then hold C++ and kernels only.

## Inventory (one row per op folder DS41 calls)

Columns:
- **Users**: other models' `tt/` code that calls the op (grep of `models/demos/*/tt`).
- **DS41 reaches**: what the shipped paths call, by code read (file:line of the model's calls).
- **Not reached**: options, arms and program factories of the op that no shipped DS41 call reaches.

The capture `bringup/results/fork_calls.json` dates from 2026-11-18 and is stale. B0 records it again at both shipped
settings. That capture is the evidence for each batch's cleaning.

| # | Op(s), current name (folder) | Origin | Users | DS41 reaches (shipped) | Not reached by DS41 (goes in the copy) | Tests: DS41's | New name / path | Original |
|---|---|---|---|---|---|---|---|---|
| 1 | `ttnn.bringup.sparse_sdpa`, `SparseKVFormat` (`sdpa/`, C++) | stock `transformer/sdpa` fork | glm53 (`sparse_sdpa`, `SparseKVFormat`), xing40 (`ring_mla`) | `sparse_sdpa` at `ROW_BFP4`+`kv_window`: the 4-bit history plus a bf16 window (attention.py:1858; `HISTORY_FORMAT=bfp4`). `BF16` on the window region (attention.py:1872, `WINDOW_KV_FORMAT=bf16_tiles`). `BF16`+`kv_window` (attention.py:1841: a bf16 history table). Packed: `kv_lanes` / `kv_lane_of_chip` / `kv_lane_map_runtime` (packed_onecall.py:178) and packed_glued.py:1465. Always `max_grid`, `attention_sink`, `k_chunk_size`. Program factories: `sparse_sdpa_device_operation`, `sparse_sdpa_lanes_device_operation`, `sparse_sdpa_program_factory`; kernels `sparse_sdpa_{reader,writer,compute}`, `sparse_sdpa_gather.hpp`, `sparse_sdpa_fused_dequant.hpp` + the common headers | the device ops `sdpa`, `chunked_sdpa`, `joint_sdpa`, `ring_joint_sdpa`, `exp_ring_joint_sdpa`, `ring_distributed_sdpa`, `sparse_ring_sdpa`, `sparse_sdpa_msa`, `ring_mla`, with their factories and ~35 kernels. `SparseKVFormat` `FP8_E4M3` / `SCALED_FP8`. Precision-only `high_precision` / `fp32_output` / `fp32_scores` / `bf16_probs`. `block_cyclic_*`, `cache_batch_idx`. `ROW_BFP8` is reached only with `WINDOW_KV_FORMAT=bfp8_blocks` (attention.py:1826, not shipped) | `tests/cases.py` DS41 entries (10 of 24 tags), `source.yaml` sparse entries; the model's `tests/test_sdpa_resync.py`, `tests/perf/test_sdpa_probe.py` | `ttnn.bringup.ds41.sparse_sdpa`, `ds41.SparseKVFormat`; `ds41/sparse_sdpa/` | stays (glm53, xing40) |
| 2 | `ttnn.bringup.ring_indexer_score_dsa`, `IndexerScoreProgramConfig` (`indexer_score/`, C++) | stock `experimental/indexer_score` fork | glm53, hy4_preview | ring op with `natural_query_blocks` / `natural_query_rows`, block-cyclic keys, `seq_subshard_axis`, `key_compression_ratio` = the layer's ratio (indexer.py:627). Block epilogue: `block_keys` + `block_max_out` + `block_max_pin` (indexer.py:760, `INDEXER_BLOCK_SELECT=on`) or `block_bias` (indexer.py:824). Packed one-call ring: `lane_rows` / `lane_starts` / `lane_kv_lens` / `lane_buffer` / `k_extra` / `k_local_extra`, `lane_ranges` / `keys_gathered` (packed_glued.py:1033, 1254; owned_keys.py). Config `max_grid_x/y`, `ccl_beyond_grid` (indexer.py:198, 348; packed_glued.py:1155). Factory `ring_indexer_score_dsa_program_factory` | non-ring `indexer_score_dsa` (only `tests/perf/test_kr_probe.py` calls it) and `indexer_score_program_factory`; `indexer_score_msa`. `chunk_start_idx_tensor` / `valid_end_tensor` / `cache_batch_idx_tensor` / `index_cache_*` (GLM / HY4 arms). fp32 DEST scoring | `tests/cases.py` DS41 (15 tags); `tests/test_indexer_resync.py`, `tests/packed/test_ring_ranges_ops.py`, `tests/perf/test_bsel_score_probe.py` | `ttnn.bringup.ds41.ring_indexer_score`, `ds41.IndexerScoreProgramConfig`; `ds41/indexer_score/` | stays (glm53, hy4) |
| 3 | `ttnn.bringup.mhc_pre_xing`, `mhc_pre_xing_pack` (`mhc_pre_ttnn/`, C++ + Python builder) | AI-generated (tt_ops_code_gen run 1045). The `_xing` entries were added for xing40; DS41 added `deepseek`, `collapse_pre`, `partials`, engram mode, `engram_gate_eps`, output buffers | glm53 (plain `mhc_pre`), xing40 (`_xing` ops) | `mhc_pre_xing(deepseek=True, collapse_pre=, partials=, hc_output=, y_output=)` (mhc.py:185, 219). `coefficients_given=True` (collapse.py:48, 54: the final collapse). `mhc_pre_xing_pack` plain (mhc.py:103, 210) and engram mode with `engram_keys` / `engram_weight` / `engram_gate_eps` (engram_add.py:101, 114). Factories `mhc_pre_xing_*`, `mhc_engram_pack_*` | plain `mhc_pre` (glm53): `mhc_pre_ttnn_device_operation` / `_program_factory`, kernels `mhc_pre_{compute,reader,writer}.cpp`. The Xing math (`deepseek=False`: `clamp_min` / `clamp_max`). The Python builder `mhc_pre_program_descriptor.py` (~900 lines, A/B only). `xing_cases.py` | `tests/cases.py` DS41 entries (20 tags) | `ttnn.bringup.ds41.mhc_pre` (was `mhc_pre_xing`), `ds41.mhc_pre_pack` (was `mhc_pre_xing_pack`); `ds41/mhc_pre/` | stays (glm53, xing40) |
| 4 | `ttnn.bringup.mhc_post` (`mhc_post_ttnn/`, C++ + Python builder) | AI-generated (tt_ops_code_gen run 1046); DS41 added `stats_weight`, `post_col` / `comb_col`, `collapse_pre`, `norm_weight`, `feed_output`, `fast`, `v2`, `feed_ports_beyond`, output buffers | glm53, xing40 | the plain program (residual.py:55, no stats). `stats_weight` + `post_col` / `comb_col` + `stats_output` / `stats_scratch` (residual.py, engram_add.py:199-224). `collapse_pre` + `norm_weight` + `feed_*` + `fast=True` + `v2=True` (mhc.py:110-134, `POST_COLLAPSE` / `NORM_IN_MHC` / `FFN_FEED=on`, `FFN_FEED_PORTS=beyond`). Factories `mhc_post_stats_*` and `mhc_post_ttnn_*`; feed kernels | `comb_transposed=False` (the Xing order). The non-`fast` collapse arms and `v2=False` (fixed True since CU.1). The Python builder `mhc_post.py`. `FFN_FEED_PORTS=grid` is a setting choice, so it stays while the setting has it | `tests/cases.py` DS41 (21 tags); the model's `test_mhc_post_{fast,v2,ports_beyond}.py` | `ttnn.bringup.ds41.mhc_post`; `ds41/mhc_post/` | stays (glm53, xing40) |
| 5 | `ttnn.bringup.rms_norm` (`rms_norm_ttnn/`, C++ + Python builder) | AI-generated (codegen run0), drop-in for `ttnn.rms_norm` | glm53, hy4, mimo_v2_6 (x2), xing40 | split program: `stats_out`, `partial_stats` + `stats_width`, `input_window`, `dtype`, `pack_precise`, `bfp8_twin`, `output_tensor` (norm.py:109-128). The default program with `weight` (norm.py:109-110, a replicated norm without window). `max_grid` everywhere | `bias`, `residual_input_tensor`, `return_residual_sum` / `residual_sum_memory_config`, sharded inputs and `RMSNormShardedMultiCoreProgramConfig`, `program_config`. The Python builder `rms_norm_ttnn.py` (most of its 21.6k lines with its tests) | `tests/cases.py` DS41 (13 tags), `source.yaml` | `ttnn.bringup.ds41.rms_norm`; `ds41/rms_norm/` | stays (5 models) |
| 6 | `ttnn.bringup.rotary_embedding_indexed` (`rotary_embedding_indexed/`, C++) | stock `deepseek_prefill/rotary_embedding_indexed` fork (synced d8954a394ca) | none | scalar form with `rotary_dim` / `rotary_offset` / `concat_prefix` / `output_tensor` (rope.py:92, 107). Chain form `rope_chain_device_operation`: `input_heads`, `output_layout=ROW_MAJOR`, `output_dtype`, `group_heads` (rope.py:133, attention.py `_q`). Includes `ckv_round_bfp4.hpp` | upstream `row_major_output`. FIX.49's `#if __has_include("ttnn/up_front_compile.hpp")` arm (main has no header) | `source.yaml` (2 DS41 tags); `tests/test_rope_resync.py` | `ttnn.bringup.ds41.rotary_embedding_indexed`; `ds41/rotary_embedding_indexed/` | deleted |
| 7 | `ttnn.bringup.update_padded_kv_cache` (`update_padded_kv_cache/`, C++) | stock `deepseek_prefill/update_padded_kv_cache` fork | none | `valid_global`, `kv_actual_global`, `slot_idx`, `max_grid` (compressor.py:770, 783); ROW_MAJOR stripes that are not whole tiles | to confirm from B0's capture: the scalar vs tensor / metadata forms DS41 does not use | `tests/cases.py` (5 DS41 tags), `source.yaml` | `ttnn.bringup.ds41.update_padded_kv_cache`; `ds41/update_padded_kv_cache/` | deleted |
| 8 | `ttnn.bringup.embedding` (`embedding/`, C++) | stock `embedding` fork (+ `max_grid`, NC.9 server order) | none | `max_grid`, `dtype`, `layout`, `memory_config` (page_copy.py:248, compressor.py:803, 855, 915); `server_start` / `server_valid` / `clamp_max` (model.py:1832) | `runtime_rows` (no DS41 call passes it): `embeddings_fused_runtime_rows_program_factory` and its 3 kernels. Which of the rm / fused / tilized-indices factories DS41 reaches: B0 capture | `source.yaml` only (no model cases) | `ttnn.bringup.ds41.embedding`; `ds41/embedding/` | deleted |
| 9 | `ttnn.bringup.topk_large_indices` (`topk_large_indices/`, C++) | stock `experimental/topk_large_indices` fork (synced d8954a394ca) + the K' 512 split body | none (`tests/ttnn/unit_tests/operations/ds41_topk/` is DS41's) | `k=512`, `valid_length`, `sub_core_grids` (indexer.py:97-102, 442, 448, 661; `INDEX_TOPK_OP=fork`) | `INDEX_TOPK_OP=stock` calls stock `ttnn.experimental.topk_large_indices` (stays stock) | `tests/cases.py` (5 DS41 tags), `source.yaml` | `ttnn.bringup.ds41.topk_large_indices`; `ds41/topk_large_indices/` | deleted |
| 10 | `ttnn.bringup.chunk_program`, `chunk_program_plan` (`chunk_program_ttnn/`, C++) | made for DS41 (NC.7 native port of its per-chunk Python programs; the native source op deleted in CU.2) | none | page copy (page_copy.py:121, 192, 298), glued rows (lane_rows.py:112), derive (glued_derive.py:251), owned send (owned_gather.py:153), stamps (gather_hide.py:124) | already cleaned by CU.2 / CU.3. CU.2 left the derive.cpp `ALIGN_ROWS=0` arms (CU.2 report) | `tests/` (4 files, DS41) | `ttnn.bringup.ds41.chunk_program`, `ds41.chunk_program_plan`; `ds41/chunk_program/` | deleted (moved) |
| 11 | `ttnn.bringup.layer_send`, `layer_send_plan` (`layer_send_ttnn/`, C++) | made for DS41 (NC.3; the native source deleted in CU.2) | none | window send (window_send.py:182, 190), snapshot sends (snapshot_send.py:250, 268, 305), glued send (packed_glued.py:622) | kinds with `S <= 6` (`PACKED_SEGS_MAX=6` is a setting choice; it stays while the setting has it) | `tests/` (3, DS41) | `ttnn.bringup.ds41.layer_send`, `ds41.layer_send_plan`; `ds41/layer_send/` | deleted (moved) |
| 12 | `ttnn.bringup.gather_engine`, `gather_engine_plan` (`gather_engine_ttnn/`, C++) | new op for DS41 (GE.1) | none | gather_engine.py:174-303 (packed and single-request engines: `PACKED_GATHER_ENGINE`, `SINGLE_GATHER_ENGINE=on`) | none known | `tests/` (3, DS41) | `ttnn.bringup.ds41.gather_engine`, `ds41.gather_engine_plan`; `ds41/gather_engine/` | deleted (moved) |
| 13 | `ttnn.bringup.ckv_bfp4_rows` + `ckv_bfp4`, `bfp_round` (`ckv_bfp4_ttnn/` Python; native `ttnn.ckv_bfp4_rows` in `ttnn/cpp/ttnn/operations/ckv_bfp4_rows/`) | new for DS41 (FIX.8, P.77, MB.4); the native op is an NC.5 port | none | `ckv_bfp4_rows` (history_gather.py:381, `POS_DYNAMIC=on`). The header `ckv_round_bfp4.hpp` (rope chain, unpack_fp8_rows) | `ckv_bfp4` (attention.py:1568-1741, compressor.py:210, 433, 1437, history_gather.py:364) and `bfp_round` (indexer.py:473, 481; compressor.py:701-755): only with `CKV_FORMAT=bfp4_rows`, `WINDOW_KV_FORMAT=bfp8_*`, `POS_DYNAMIC=off` or `INDEX_K_SOURCE=private` (P1.8 table; CC.1's audited chunks have no such row). Both are still Python `ProgramDescriptor` + `generic_op` (ckv_bfp4.py:177, 239, 317, 351): rule 21. Options `prepared` (retired, ignored), `prefix`, `dynamic_row0`, `rounded` | `tests/` (6, DS41); `tests/ttnn/unit_tests/operations/ckv_bfp4_rows/` (6) and `ds41_ckv_bfp4/` (6) | `ttnn.bringup.ds41.ckv_bfp4_rows` (C++ in `ds41/ckv_bfp4/`); `ckv_bfp4` / `bfp_round`: owner decision (below) | deleted: the Python folder and the native op |
| 14 | `ttnn.bringup.pack_fp8_rows`, `unpack_fp8_rows` (`fp8_rows_ttnn/` Python alias; natives `ttnn/cpp/ttnn/operations/{pack,unpack}_fp8_rows/`) | new for DS41 (P.39, P.76); NC.5 ports | none | pack (compressor.py:330, `INDEX_K_SERVED=fp8_row192`). Unpack with `batch` / `row_lo` / `row_hi` / `whole_grid` (index_keys.py:130, `INDEX_K_SOURCE=served`) | unpack's `common_values` doc probe (index_keys.py:145); the `_PREPARED` key record (fp8_rows.py:67) | `tests/` (4); `tests/ttnn/unit_tests/operations/{pack,unpack}_fp8_rows/` (10, incl. `pre_migration/`) | `ttnn.bringup.ds41.pack_fp8_rows`, `ds41.unpack_fp8_rows`; `ds41/fp8_rows/` | deleted (both natives) |
| 15 | `ttnn.bringup.pair_pool` (`pair_pool_ttnn/` alias; native `ttnn/cpp/ttnn/operations/pair_pool/`) | new for DS41 (P.24); NC.5 port | none | compressor.py:1163 (`output_tensor`, `max_grid`) | none | `tests/` (3); `tests/ttnn/unit_tests/operations/pair_pool/` (4) | `ttnn.bringup.ds41.pair_pool`; `ds41/pair_pool/` | deleted |
| 16 | `ttnn.bringup.block_gather`, `block_keys`, `block_max_bf16` (`block_select_ttnn/` alias; natives in `ttnn/cpp/ttnn/operations/block_{gather,keys,max_bf16}/`) | new for DS41 (PB.BM); NC.6 ports | none | indexer.py:438, 446, 449 (`INDEXER_BLOCK_SELECT=on`, `strip_major=True` its only form) | none | `tests/` (3); `tests/ttnn/unit_tests/operations/block_*` (15) | `ttnn.bringup.ds41.block_gather` / `block_keys` / `block_max_bf16`; `ds41/block_select/` | deleted (3 natives) |
| 17 | `ttnn.bringup.grouped_matmul` (`grouped_matmul_ttnn/` alias + `bank.py`; native `ttnn/cpp/ttnn/operations/grouped_matmul/`) | new for DS41 (P.81); NC.1 port | none | wo_a and the wq_b bank (attention.py:1439, 1933): `w_layout` (bank), `concat_out`, `one_group`, `x_ahead`, `w_inflight`, `block_w`, `depth`, `rt`, `output_tensor`, `max_grid`. `bank.plan` / `supported` (attention.py:64-65) | `diag` (diagnostic stubs). `bank.py:32` reaches into moe_block_ttnn | `tests/` (5); `tests/ttnn/unit_tests/operations/grouped_matmul/` (5); the model's `tests/woa/*` | `ttnn.bringup.ds41.grouped_matmul`; `ds41/grouped_matmul/` + `ds41/host/gmm_bank.py` | deleted |
| 18 | `ttnn.bringup.fabric_reduce_scatter` (`fabric_reduce_scatter_ttnn/` alias + `prepare` + `fabric_all_gather_py.py`; native `ttnn/cpp/ttnn/operations/fabric_reduce_scatter/`) | Marko Staletovic's `mstaletovic/mimo-v2-dp` example op; NC.2 native port for DS41 | glm53 (the op, and `fabric_all_gather_py.plan`) | `tp_sum` and `_rs_bf16` (ccl.py:122, 338): `cluster_axis`, `dim` 2 / 3 (`TP_SUM_BLOCKS=cols`), `num_links`. `cache_descriptors` / `program_hash` / `prepared` are accepted no-ops. `prepare()` at load (ccl.py:200); `_num_banks` (ccl.py:178) | `scheme="dual_cycles"`, `cluster_axis=None` (snake), `placement="simple"`. `exact_fp32_add` (ccl.py:338 `exact=`): CU.2 left its reach unshown, so B0's capture decides. The no-op keyword arguments themselves | `tests/cases.py` (11 DS41 tags, 4 glm53); `tests/ttnn/unit_tests/operations/fabric_reduce_scatter/` (4) | `ttnn.bringup.ds41.fabric_reduce_scatter`; `ds41/fabric_reduce_scatter/` + `ds41/host/fabric_plan.py` | stays (glm53): the legacy folder and the native op |
| 19 | `ttnn.bringup.moe_block.*` (`moe_head`, `sparse_dispatch_2d`, `routed_experts_combine`, `moe_tail`, `moe_block_plan`, `moe_block_arena_spec`, `MoEBlockResources`, `MoEDtypes`, `FlatLayoutOptions`, `prepare_moe_head_weights`, `plan_moe_head` / `plan_moe_tail`) (`moe_block_ttnn/`, C++, 192 files) | stock `experimental/moe_block` fork (synced to main df3639eede3 by P1.7), + split rows, `weights_nk`, `x_min_piece_bytes`, `down_banks_nearest`, `shared_scatter_columns`, `router_canonical_sum`, `common/mesh_chip_exchange` | none (Kimi-K3's `moe_block_ffn.py` uses stock `ttnn.experimental.moe_block`) | every op above through `models/demos/moe_block/tt/moe_block.py` (`self.mb` = the fork: moe_block_v2_adapter.py:103, 186-198). Split rows on (`MOE_BLOCK_SPLIT_ROWS=on`); `weights_nk=True`; `x_min_piece_bytes` 8192 (`EXPERT_X_PIECES=min8k`); `down_banks_nearest=False` (`MOE_DOWN_BANKS=rotate`); `shared_scatter_columns` / `router_canonical_sum` per `MOE_HEAD_ORDER` (adapter :325-326). The inner `flat_routed_expert` through `routed_experts_combine` | `down_banks_nearest=True` and `MOE_HEAD_ORDER=source` (setting choices: they stay while the settings have them). The source's own op tests were never run on the fork (README "Limits") | `tests/` (1) + `source.yaml`; the model's `test_p17_moe_block_fork.py`, `test_p17_x_pieces.py`, `test_moe_head_scatter_columns.py` | `ttnn.bringup.ds41.moe_block.*` (same submodule names); `ds41/moe_block/` + `ds41/host/moe_weights.py` | deleted (moved) |
| 20 | `flat_routed_expert_ttnn.bank_major.pinned_upload` (Python helper only; experts.py:169) | Marko's flat expert (`mstaletovic/combine-lean-sender-llk`) | glm53 (`FlatRoutedExpert`), glm53_lb tests, deepseek_v3_d_p Kimi test | `pinned_upload` / `PinnedStager` at weight upload (load time) | the whole flat op (DS41's experts run in moe_block's own `flat_routed_expert`) | none | copy `pinned_upload` (+ what it needs of the 466-line `bank_major.py`) to `ds41/host/expert_upload.py` | stays (glm53) |

Not in the table, because DS41 does not call them:
- legacy forks (other models only): `dispatch`, `combine`, `offset_cumsum`, `unified_routed_expert_ffn`, `moe_ag`,
  `prepare_chunk_recurrence`, `flat_routed_expert_ttnn`'s op.
- retired forks: `moe_grouped_topk`, `fabric_all_gather`, `high_bw_all_gather`, `combine_rf`, `moe_block_main`, the
  cap-only forks. Their folders `fabric_all_gather_ttnn/` and `moe_grouped_topk/` hold only untracked `__pycache__`
  (local leftovers; nothing in git).
- the branch's edit of the stock `deepseek_prefill/moe_grouped_topk` (`fp32_selection` normalization, kept for
  glm53_flash_d_p tt/router.py). DS41's router is in the MoE block.

## Outside ttnn/ttnn/bringup: C++ and bindings the branch added that DS41 uses

| Item | Path | Origin | Users | Plan |
|---|---|---|---|---|
| 9 native ops `ttnn.grouped_matmul`, `fabric_reduce_scatter`, `pair_pool`, `pack_fp8_rows`, `unpack_fp8_rows`, `ckv_bfp4_rows`, `block_gather`, `block_keys`, `block_max_bf16` | `ttnn/cpp/ttnn/operations/<op>/` (12.9k lines), registered in `ttnn-nanobind/__init__.cpp` and `operations/CMakeLists.txt`; tests `tests/ttnn/unit_tests/operations/<op>/` | made for DS41 (NC.1-NC.6 ports of its Python programs) | DS41 only, except `fabric_reduce_scatter` (glm53 through `ttnn.bringup.fabric_reduce_scatter`) | move into ds41 (rows 13-18); `fabric_reduce_scatter`'s native op stays for glm53 |
| `ttnn.get_neighbor_eth_directions` binding | `ttnn/cpp/ttnn-nanobind/fabric.cpp` (+21 lines; not on main), exported in `ttnn/ttnn/__init__.py:170` | Marko (6eff346c014), carried (735771c18cc) | DS41 `tt/mesh_plan.py:60`; `fabric_all_gather_py.py:729` (glm53's planner) | stays: a core fabric binding, not an op, and glm53 needs it too. Owner: upstream it, or keep it as a carried change |
| `ttnn.bringup` package and registration | `ttnn/ttnn/__init__.py` (+27), `ttnn/CMakeLists.txt` (+2), `ttnn-nanobind/__init__.cpp` (`m_bringup`) | bring-up framework | every model | stays (framework) |
| `ccl_host`, `program_specs`, `mcast_host`, `tensor` / `tensor_accessor_args` additions, the kernel_lib files | `ttnn/cpp/ttnn-nanobind/*`, `ttnn/cpp/ttnn/kernel_lib/*` | llk_helper_library | DS41 uses none of the branch-only API (MN.1, FIX.49) | stays (owner: helper-library code is not removed) |
| `ttnn/ttnn/operations/_op_contract.py` | helper library | the forks reach it only through `ttnn.bringup._contract` (FIX.49) | stays; ds41 gets its own `_contract.py` |
| `up_front_compile.hpp` | helper library | the rotary fork, under `__has_include` (FIX.49) | stays; the ds41 copy keeps the `__has_include` guard or drops the deferral (output-neutral) |
| Python block `models/demos/moe_block/` (block + `flat_gather.py` + tests, 2.7k lines; not on main) | from Marko's MoE block stack | DS41 (on the fork, by swapping `ttnn.experimental.moe_block`), Kimi-K3 `deepseek_v3_d_p/tt/kimi_k3/moe_block_ffn.py` (on stock) | stays (Kimi). DS41 keeps the swap, now to `ttnn.bringup.ds41.moe_block`. Owner: should DS41 own a copy of the block under its `tt/` instead (the swap patches a stock module at run time)? |
| main's code DS41 imports | `deepseek_v3_d_p/tt/moe/init_helpers.ExpertMapping`, `deepseek_v3_d_p/tt/tt_ccl`, `deepseek_v3_b1/micro_ops/dram_zero_fill` (served.py:93, load time only, `generic_op`) | main | many | stays (stock) |

## The Python-built programs on DS41's code paths (rule 21)

| Program | Where | On shipped paths | Plan |
|---|---|---|---|
| `ckv_bfp4`, `bfp_round` (fork) | `ckv_bfp4_ttnn/ckv_bfp4.py:177-351`, `generic_op` | no (row 13) | owner decision, one of: (a) port both to native ops in `ds41/ckv_bfp4/`; (b) remove them with the switch arms that reach them (`CKV_FORMAT=bfp4_rows`, `WINDOW_KV_FORMAT=bfp8_blocks` / `bfp8_tiles`, `POS_DYNAMIC=off` history pack, `INDEX_K_SOURCE=private`), a CU-style cleanup |
| `TailSend` | `tt/tail_send.py:189-258` | no (`DECODER_SKIP=replay128` only) | as (a) / (b); P1.8 recorded it as an off path |
| `ChipRows` | `tt/packed_glued.py:390-441` | no (`PACKED_GLUED_DYNAMIC=off` with several ring calls) | as above |
| `zero_fill` | `tt/served.py:93-134` (main's `DRAMZeroFill` micro-op) | load / slot allocation only | stays (main's own Python micro-op) |
| WindowSend's `ProgramDescriptor` | `tt/window_send.py:140` | yes, but only as the holder of `setup_fabric_connection` arguments; the program runs as `ttnn.bringup.layer_send` | no change |

## Gotchas each batch must handle

1. **Doc-string probes.** These functions read an op's `__doc__` to decide a code path:
   - `packed_onecall._has_lane_kv` (`sparse_sdpa`, packed_onecall.py:165)
   - `packed_onecall._has_one_ring` (packed_onecall.py:198)
   - `owned_keys` (owned_keys.py:51)
   - `packed_glued` (packed_glued.py:83, 101)
   - `index_keys` (`unpack_fp8_rows`, index_keys.py:145)

   Pointed at a renamed or missing op, they return False and the model takes another path without an error. The batch
   that moves the op must rewrite them to the ds41 name. Better: delete them, since the ds41 copy always has the
   option. Check them in the same gate.
2. **The core audit classifies ops by the last part of the name** (`tests/perf/test_core_audit.py:79-104`). Renaming
   `mhc_pre_xing` to `mhc_pre` makes it `"whole"` (matmul), and the non-matmul cap checks change verdict. B4 must
   adjust the classifier in the same task (a test edit the task must allow). `_MM_BRINGUP` matches on `"bringup" in
   name`, and the ds41 names keep that.
3. **47 test files under `models/demos/deepseek_v41_flash_d_p/tests` name `ttnn.bringup.*` directly** (35 files under
   `tt/`). After a batch, F327's lint refuses any new line that names a non-ds41 fork. Each batch's paths must include
   the model tests it renames. Those are frozen tests, so the owner allows the edit in the task.
4. **Weight caches and plan hashes**: a move must leave the routed-expert cache valid (no `.moe_main` / plan key
   change). The cache names come from `expert_cache_prefix` and the plan, not the folder (to confirm in B6). JIT kernel
   paths change, so each batch has one cold kernel build and no bit change.
5. **Program-cache keys** include the device-op type name. The new namespace means new keys but the same programs: the
   strict no-rebuild check counts builds after warm-up and still holds.

## Move plan (each batch one gated task)

Every batch gate:
- `./build_metal.sh` rc 0, and `tests/test_tree_imports.py` with `tree_import_errors == 0`.
- `fork_scope --spec` refusals limited to the ops not yet moved.
- cross_branch at 5120, 8192 and 8192 decode, bit-identical: `CROSS_REF_LABEL=bt_cc1_5120` / `bt_cc1_8192` /
  `bt_cc1_8192_decode`, mismatch 0, repeat mismatch 0.
- every `determinism_max_abs_diff*` = 0.
- strict packed no-rebuild: 0 builds after warm-up.
- the moved ops' fork tests on DS41's shapes only: their `tests/cases.py` DS41 entries and the unit tests that moved
  in.
- no fork regression suites on this box (Phase 1 rule).

Sizes are lines of code copied or moved, then the share kept after cleaning (estimated from the file lists above).

### B0: namespace, records, capture (no model change)

| Item | Change | Size |
|---|---|---|
| spec | owner: `forks: {namespace: ds41}` in `bringup/spec.yaml` and `ledgers/galaxy_8x4-full/spec.yaml` | 2 lines |
| fork-call capture | record `fork_calls.json` again at 5120 shipped and at the packed 8192 switches (fork_capture). This is the exact option set per op, the evidence for every batch's cleaning | 1 model run |
| ds41 skeleton | created by the first `fork_op.py --model ds41` of B1 (no empty folder now) | 0 |

### B1: DS41-only legacy C++ forks, copied as-is then cleaned (smallest risk)

| Op | From -> to | Clean | Size |
|---|---|---|---|
| topk_large_indices | `topk_large_indices/` -> `ds41/topk_large_indices/` | none to little (DS41 only) | 4.3k, ~4k kept |
| update_padded_kv_cache | -> `ds41/update_padded_kv_cache/` | forms B0 shows unused | 2.8k, ~2k |
| embedding | -> `ds41/embedding/` | `runtime_rows` factory + 3 kernels, factories B0 shows unused | 3.5k, ~2.5k |
| rotary_embedding_indexed | -> `ds41/rotary_embedding_indexed/` (+ `ds41/common/kernels/ckv_round_bfp4.hpp`) | `row_major_output` and the up_front_compile guard | 3.4k, ~3k |
| originals | the 4 folders deleted; bringup_nanobind.cpp loses 4 binds; INDEX.md entries move to the ds41 section | | -14k |
| model | rope.py, indexer.py, compressor.py, model.py, page_copy.py and their tests renamed to `ttnn.bringup.ds41.*` | | ~30 lines + ~10 test files |

### B2: DS41-made C++ ops (chunk_program, layer_send, gather_engine)

| Op | From -> to | Clean | Size |
|---|---|---|---|
| chunk_program (+plan) | `chunk_program_ttnn/` -> `ds41/chunk_program/` | derive.cpp `ALIGN_ROWS=0` arms (the CU.2 leftover) | 2.0k |
| layer_send (+plan) | `layer_send_ttnn/` -> `ds41/layer_send/` | the `combine_rf` comment in device_operation_types.hpp | 2.3k |
| gather_engine (+plan) | `gather_engine_ttnn/` -> `ds41/gather_engine/` (from the "new ops" block of bringup_nanobind.cpp) | none | 1.2k |
| originals | deleted | | -5.5k |
| model | page_copy, lane_rows, glued_derive, owned_gather, gather_hide, window_send, snapshot_send, packed_glued, gather_engine | | ~25 lines |

### B3: DS41-made natives in ttnn/cpp, small ones (pair_pool, fp8_rows, block_select, ckv_bfp4_rows)

| Op | From -> to | Clean | Size |
|---|---|---|---|
| pair_pool | native `operations/pair_pool/` + `pair_pool_ttnn/` -> `ds41/pair_pool/` (binds as `ds41.pair_pool`; the alias goes) | none | 0.9k C++ + 0.2k |
| pack / unpack_fp8_rows | 2 natives + `fp8_rows_ttnn/` -> `ds41/fp8_rows/` (2 ops) | `common_values` probe and `_PREPARED` record; the `pre_migration/` tests | 1.9k + 0.6k |
| block_gather / keys / max_bf16 | 3 natives + `block_select_ttnn/` -> `ds41/block_select/` | none | 2.4k + 0.2k |
| ckv_bfp4_rows | native + `ckv_bfp4_ttnn/` -> `ds41/ckv_bfp4/` (`ckv_round_bfp4.hpp` now from ds41/common) | `ckv_bfp4` / `bfp_round`: owner (a) port or (b) remove with their switch arms; until then copied unchanged (Python) | 1.2k + 1.7k |
| registration | `ttnn-nanobind/__init__.cpp`, `operations/CMakeLists.txt` lose 7 ops; `tests/ttnn/unit_tests/operations/{pair_pool,pack_fp8_rows,unpack_fp8_rows,block_*,ckv_bfp4_rows,ds41_ckv_bfp4,ds41_lowbit}` move into the forks' tests | | paths outside ttnn/ttnn/bringup: the task must list them |
| originals | deleted (natives and Python folders) | | -9k |

### B4: shared AI-generated forks, copied and cleaned (rms_norm, mhc_pre, mhc_post)

| Op | From -> to | Clean | Size |
|---|---|---|---|
| rms_norm | `rms_norm_ttnn/` -> `ds41/rms_norm/` (C++ only, no package) | `bias`, `residual_input_tensor`, `return_residual_sum`, sharded / `program_config`, the Python builder and its tests; other models' cases | 21.6k, ~6k kept |
| mhc_pre / mhc_pre_pack | `mhc_pre_ttnn/` -> `ds41/mhc_pre/`, renamed from `_xing` | plain `mhc_pre` (glm53) factory + 3 kernels, the Xing clamp math, the Python builder, `xing_cases.py` | 14.5k, ~5k |
| mhc_post | `mhc_post_ttnn/` -> `ds41/mhc_post/` | `comb_transposed=False`, non-`fast` / `v2=False` arms, the Python builder | 10.6k, ~6k |
| `_contract.py` | -> `ds41/_contract.py`; the 3 translators import it | | 30 lines |
| core audit | `tests/perf/test_core_audit.py` classifier for `mhc_pre` (gotcha 2) | | ~3 lines |
| originals | stay (glm53, xing40, hy4, mimo) | | 0 |

### B5: shared stock forks, copied and cleaned (sparse_sdpa, ring indexer score, fabric_reduce_scatter)

| Op | From -> to | Clean | Size |
|---|---|---|---|
| sparse_sdpa | `sdpa/` -> `ds41/sparse_sdpa/` | every device op but `sparse_sdpa` / `sparse_sdpa_lanes` (9 device ops, ~35 kernels), FP8 formats, precision-only options, block_cyclic | 53k, ~9k kept |
| ring_indexer_score | `indexer_score/` -> `ds41/indexer_score/` | non-ring `indexer_score_dsa`, `indexer_score_msa`, the tensor-start / index-cache arms | 10.5k, ~6k |
| fabric_reduce_scatter | native + `fabric_reduce_scatter_ttnn/` -> `ds41/fabric_reduce_scatter/` (C++) + `ds41/host/fabric_plan.py` (`prepare`, `_num_banks`, the planner part of `fabric_all_gather_py.py`) + `ds41/_testing/mesh.py` | `dual_cycles`, snake, `placement="simple"`, the no-op keyword arguments (and the 2 model calls passing them); `exact_fp32_add` per B0 | 2.7k C++ + 2.9k Py, ~3.5k |
| doc probes | packed_onecall, owned_keys, packed_glued (gotcha 1) | | ~10 lines |
| originals | stay (glm53, xing40, hy4) | | 0 |

### B6: the MoE block

| Op | From -> to | Clean | Size |
|---|---|---|---|
| moe_block.* | `moe_block_ttnn/` -> `ds41/moe_block/` (submodule `ttnn.bringup.ds41.moe_block`) | what B0 shows unused (no option is unused today: every delta is DS41's) | 39.6k moved |
| weights | `flat_routed_expert_weights.py` -> `ds41/host/moe_weights.py`; adapter :111 and grouped_matmul's bank import point there | | ~0.5k |
| pinned upload | `bank_major.pinned_upload` / `PinnedStager` -> `ds41/host/expert_upload.py` (experts.py:169) | the rest of bank_major | ~0.3k of 0.47k |
| adapter | moe_block_v2_adapter.py `_mb()` -> `ttnn.bringup.ds41.moe_block` (the stock-module swap stays unless the owner asks for a block copy) | | ~5 lines |
| originals | `moe_block_ttnn/` deleted; `flat_routed_expert_ttnn/` stays (glm53) | | -39.6k |

### B7: close

| Item | Change |
|---|---|
| lint | `python -m models.demos.common.bringup.testing.fork_scope --spec <spec>`: 0 refusals over all of DS41's code |
| INDEX.md | the ds41 section is complete; legacy entries that lost DS41 as a user drop it from "Used by" |
| tree imports | `KEPT_FORKS` / docs in `tests/test_tree_imports.py` name the ds41 folder |
| capture | `fork_calls.json` recorded again on the ds41 names |
| rule 21 | the owner's choice for `ckv_bfp4` / `bfp_round` / `TailSend` / `ChipRows` done (port or remove), if not in B3 |

Order and risk: B1 and B2 change only paths and names; nothing is shared, so these batches carry the least risk.
B3 also touches the core `ttnn-nanobind` and CMake registration. B4 and B5 delete code that other models' copies keep,
so a wrong "unused" verdict fails loudly (a refused or missing keyword), except where a doc probe hides it (gotcha 1).
B6 moves the largest folder but cleans nothing.

## Owner decisions

1. Set `forks: {namespace: ds41}` in both specs (B0).
2. `ckv_bfp4` / `bfp_round` (and the off-path `TailSend`, `ChipRows`): port them to native ops, or remove them with
   their switch arms (rule 21).
3. `get_neighbor_eth_directions`: upstream it, or keep it as a carried change.
4. The MoE Python block: keep the run-time swap of `ttnn.experimental.moe_block`, or give DS41 its own block copy in
   `tt/`.
5. The ds41 host helper package name (`ttnn.bringup.ds41.host`), versus moving the helpers into the model's `tt/`.
6. Allow model test edits (renames, the core-audit classifier) in each batch's paths.
