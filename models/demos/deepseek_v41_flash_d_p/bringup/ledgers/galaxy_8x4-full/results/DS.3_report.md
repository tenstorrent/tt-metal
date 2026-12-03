# DS.3: the ds41 op folder, batches B2-B5

Every custom op DS41 calls, except the MoE block (B6), is now `ttnn.bringup.ds41.*`, from `ttnn/ttnn/bringup/ds41/`. Each
copy is cleaned of what DS41 does not call. The tree this started from is `0ecfeeca7c5` (DS.2).

The bar was bit identity. test_cross_branch at 5120 vs bt_cc1_5120 found **0 of 91 entries differing, twice**: after
B2 + B3, then after B4 + B5. The 8192 records (bt_cc1_8192, bt_cc1_8192_decode) were not run in this step; see "For
the next step".

## What moved, per op

"Lines" counts every file. "C++" counts .cpp / .hpp / CMake only. Before = the source at `0ecfeeca7c5`, after = the
ds41 folder now. For a native op, "before" is the `ttnn/cpp/ttnn/operations/<op>` folder alone. Its Python alias
package is listed under "Python packages" below.

| op (ds41 folder) | from | lines before -> after | C++ before -> after | removed / changed |
|---|---|---|---|---|
| chunk_program | legacy `chunk_program_ttnn` (deleted) | 2139 -> 2103 | 2017 -> 2017 | Nothing in the code. CU.2 / CU.3 had already cleaned it: derive.cpp's `ALIGN_ROWS` 0 arm is gone, and a `static_assert` keeps it out. |
| layer_send | legacy `layer_send_ttnn` (deleted) | 2508 -> 2483 | 2410 -> 2410 | The stale `ttnn.bringup.combine_rf` reference: a comment, device/layer_send_device_operation_types.hpp:36. |
| gather_engine | legacy `gather_engine_ttnn` (deleted; it was bound from the "new ops" block of bringup_nanobind.cpp) | 1485 -> 1410 | 1271 -> 1271 | Nothing. |
| pair_pool | native `operations/pair_pool` (deleted) + `pair_pool_ttnn` (deleted) | 942 -> 1190 | 942 -> 943 | The alias package. The API namespace moved to `ttnn::bringup::ds41` (DS41-473). The golden suite moved to tests/unit. |
| pack_fp8_rows | native `operations/pack_fp8_rows` (deleted) + `fp8_rows_ttnn` (deleted) | 766 -> 1084 | 766 -> 767 | The alias. |
| unpack_fp8_rows | native `operations/unpack_fp8_rows` (deleted) | 1174 -> 1618 | 1174 -> 1175 | The alias and its `_PREPARED` view: the tests read `ttnn._ttnn.operations.bringup.ds41.unpack_fp8_rows_program_keys()`. The compute kernel includes ds41/common/kernels/ckv_round_bfp4.hpp. The model's `common_values` doc probe (tt/index_keys.py:142-145) is deleted. |
| block_gather, block_keys, block_max_bf16 | natives `operations/block_*` (**kept**, see below) | 820 -> 1041, 708 -> 802, 826 -> 920 | +1 line each | The alias. The golden suite test_block_select.py (all three ops) is in block_gather/tests/unit. |
| ckv_bfp4_rows | native `operations/ckv_bfp4_rows` (**kept**) | 1244 -> 1477 | 1244 -> 1165 | The alias, and `_ROWS_PREPARED`: the count is `ttnn._ttnn.operations.bringup.ds41.ckv_bfp4_rows_programs_built()`. The kernels' private copy of ckv_round_bfp4.hpp: they include ds41/common/kernels/ckv_round_bfp4.hpp. |
| bfp_pack (Python: `ckv_bfp4`, `bfp_round`) | `ckv_bfp4_ttnn` (**kept**) | 2025 (whole package) -> 1759 | n/a | The ckv_bfp4_rows alias. Still `generic_op` programs (rule 21: DS.4 ports them). Registered by ds41/__init__.py PYTHON_OPS. |
| grouped_matmul | native `operations/grouped_matmul` (deleted) + `grouped_matmul_ttnn` (deleted) | 1758 -> 2254 | 1758 -> 1759 | The alias. The host helpers are `ttnn.bringup.ds41.host.gmm` (plan / supported / column_split) and `.gmm_bank` (bank.py; it still imports moe_block_ttnn's flat_routed_expert_weights until B6). |
| fabric_reduce_scatter | native `operations/fabric_reduce_scatter` (kept for glm53) | 2742 -> 3516 | 2742 -> 2668 | The no-op `cache_descriptors` / `program_hash` / `prepared` and their refusals (fabric_reduce_scatter.cpp:68-84, 123-128, 188-197, 200-202; .hpp:55-69). The `descriptor_cache_entries` binding. `prepare` is now `ttnn.bringup.ds41.fabric_reduce_scatter_prepare`. tt/ccl.py drops the three kwargs and `fabric_all_gather_py._num_banks`, which is now `mesh.dram_grid_size()`. Kept: scheme, placement, topology, exact_fp32_add, output, scratch_tensor (DS41-476). DS41's cases (tests/cases.py) and 3 unit files were copied in; `_testing/mesh.py` is copied to ds41/_testing. |
| rms_norm | legacy `rms_norm_ttnn` (kept) | 27051 -> 11211 | 10207 -> 10169 | The Python builder (rms_norm_ttnn.py, rms_norm_ttnn_program_descriptor.py, program_config.py, __init__.py). The `_rms_norm_ttnn_program_descriptor` binding. The generation documents. tests/source.yaml and its baseline. Other models' cases (12). 15 unit files that need the builder or test unused options. The translator imports ds41/_contract.py. |
| mhc_pre (was mhc_pre_xing), mhc_pre_pack (was mhc_pre_xing_pack) | legacy `mhc_pre_ttnn` (kept) | 19259 -> 5291 | 6876 -> 3207 | The plain mhc_pre (glm53's): mhc_pre_ttnn.{cpp,hpp}, its device op, factory and 3 kernels, perf_instrumentation.hpp, the descriptor binding. The Python builder, the goldens, and the xing40 cases (xing_cases.py; the DS41 entries are tests/cases.py). The arguments `deepseek`, `clamp_min`, `clamp_max`: mhc_pre_xing.cpp now sets `deepseek = !coefficients_given`, which is exactly how DS41 called it (capture: deepseek true 74 / 74, coefficients_given 2). tt/mhc.py drops `deepseek=True`. |
| mhc_post | legacy `mhc_post_ttnn` (kept) | 14585 -> 8900 | 6780 -> 6745 | The Python builder, the descriptor binding, the goldens, other models' cases, and 5 unit files (test_mhc_post, cpp_parity, dataflow_knobs, perf, streams). |
| sparse_sdpa (+ `SparseKVFormat`) | legacy `sdpa` (kept) | 55797 -> 14498 | 50495 -> 12270 | 88 files: every SDPA device op but sparse_sdpa / sparse_sdpa_lanes (sdpa, chunked, joint, ring_joint, exp_ring_joint, ring_distributed, sparse_ring, sparse_sdpa_msa, ring_mla / flash_mla), their factories, kernels and API files, and their 12 bindings. The ring_mla / narrow-V unit tests, other models' cases, and the stock non-sparse entries of source.yaml. |
| indexer_score (`ring_indexer_score`, was ring_indexer_score_dsa) | legacy `indexer_score` (kept) | 11751 -> 10071 | 8318 -> 8001 | The non-ring `indexer_score_dsa` and `indexer_score_msa` entry points (device op .cpp:1462-1542 + their .hpp declarations + bindings). The unit tests fp32_dest and key_stride. Other models' cases. source.yaml and its baseline (every carried test used the non-ring frontend). The doc probes of this op are deleted (tt/packed_glued.py `_max_bufs` / `_has_ranges`, tt/packed_onecall.py `_has_one_ring`, tt/owned_keys.py `_has_fork`), and so is packed_onecall `_has_lane_kv` (sparse_sdpa). All of them are now constants equal to what the probes returned on the legacy ops (checked: "(up to 8)", lane_ranges, lane_rows, keys_gathered, kv_lanes and common_values all in the docs). |

Python packages: pair_pool_ttnn 291, fp8_rows_ttnn 803, grouped_matmul_ttnn 973 lines deleted; ds41/host 330 lines
new. tests/ttnn/unit_tests/operations: pair_pool, pack_fp8_rows, unpack_fp8_rows, grouped_matmul (pre_migration
suites) and ds41_topk, ds41_lowbit, ds41_ckv_bfp4 deleted, 4475 lines. The pre-migration suites tested the native port
against the Python route that no longer exists. Their host-perf files needed the migration driver's modules. The DS41
profile benches moved: test_profile_topk to ds41/topk_large_indices/tests/perf (DS41-471 fixed: it names the ds41
op), test_profile_ckv / test_profile_lowbit to ds41/bfp_pack/tests/perf. The ad-hoc probes and kernels of
ds41_ckv_bfp4 were deleted.

### Kept, against DS.1's plan: ckv_bfp4_ttnn, block_select_ttnn and the natives ckv_bfp4_rows, block_gather, block_keys, block_max_bf16

All six are unchanged at their old paths. DS41 calls only the ds41 copies. Two tests in the kept legacy forks use
them (DS41-475):
- sdpa/tests/unit/test_sparse_sdpa_row_bfp4.py loads ckv_bfp4_ttnn/tests/reference.py at import. With the package
  deleted, test_tree_imports failed with tree_import_errors 1.
- indexer_score/tests/unit/test_block_max_compute.py calls ttnn.bringup.block_max_bf16 (and test_held_mesh loads it).

F327 refuses any edit to a kept legacy fork, and F328 retires only whole folders. The legacy packages and their
natives therefore stay, as the owner's rule keeps an original that another fork uses. Owner: drop those two DS41
tests from the legacy sdpa / indexer_score forks (they are in ds41/sparse_sdpa and ds41/indexer_score now), then
delete the six.

### Left for a later cleanup

These arms sit in the kernels' compile-time argument positions or the program factories, so removing them is
riskier than the bar allows in one step:
- rms_norm's bias / residual / return_residual_sum / sharded / program_config arms.
- mhc_pre's Xing kernel arm (`MHC_XING_DEEPSEEK` undefined, compiled only for the coefficients_given collapse,
  which runs no coefficient math).
- mhc_post: `comb_transposed=False`, non-fast, v2=False.
- sparse_sdpa: FP8_E4M3 / SCALED_FP8, high_precision / fp32_output / fp32_scores / bf16_probs, block_cyclic_*,
  cache_batch_idx.
- indexer_score's non-ring program factory, and its tensor-start / index-cache arms.
- fabric_reduce_scatter: whatever the next capture shows unused (DS41-476).

## Registration and records

- `ttnn-nanobind/__init__.cpp` and `operations/CMakeLists.txt` lose pair_pool, pack_fp8_rows, unpack_fp8_rows and
  grouped_matmul (4 includes, 4 submodules, 12 CMake lines). ckv_bfp4_rows and block_* stay registered (see above).
- `bringup_nanobind.cpp` loses layer_send, chunk_program and gather_engine.
- `bringup/__init__.py` PYTHON_OPS loses pair_pool, pack/unpack_fp8_rows and grouped_matmul. ds41/__init__.py
  PYTHON_OPS gains ckv_bfp4 and bfp_round (folder bfp_pack: a package named after an op would shadow it).
- Every copy binds with the bind_function prefix `"ttnn.bringup.ds41."`. The default `"ttnn."` would register the
  fabric_reduce_scatter copy's wrapper type twice next to the native op.
- ds41/_contract.py (copy) for the rms_norm / mhc translators; ds41/_testing/mesh.py (copy) for fabric_reduce_scatter's
  unit tests.
- INDEX.md: the ds41 section has 18 new entries. The legacy entries of the 6 deleted folders are gone.
- Each copy has a README.md (from its source, with Origin and Used by) and a CHANGELOG.md with one DS.3 entry.
- Model: tt/ and tests/ call `ttnn.bringup.ds41.*` (66 files).
- The core audit (DS41-467): tests/perf/test_core_audit.py has no `mhc_pre` rule now. ds41.mhc_pre has no matmul;
  the plain mhc_pre with its projection was glm53's.
- Model test wrappers load fork tests by path (DS41-474): test_ckv_bfp4_rows, woa/test_gmm_*, test_woa_fork_bank,
  test_mhc_post_{fast,v2,ports_beyond}.

## fork_scope

`python -m models.demos.common.bringup.testing.fork_scope --spec <spec>`: **180 refusals before, 15 after**. All 15
are the MoE (B6): ttnn.bringup.moe_block 3, moe_block_ttnn 2, flat_routed_expert_ttnn 1 (lines).
`fork_scope.violations` / `ops_lint.violations` on every changed file: 0 / 0.

## Build and tests

- `./build_metal.sh`: rc 0 three times. B2 + B3, then B4 + B5, then the restore of the 4 natives. The first B3
  build failed on `ttnn::pair_pool` etc. in the bindings (DS41-473), fixed before the check.
- CPU import: every ds41 name is a FastOperation / nb_func. mhc_pre_xing, indexer_score_dsa, scaled_dot_product_attention
  and ring_mla are gone from ds41.
- test_cross_branch 5120 (gate unit, resident runner): 0 of 91 differ after B2 + B3, and 0 of 91 after B4 + B5.
- test_tree_imports (gate unit): PASS, 1721 modules, 0 errors, refs 0 / 0 / 0 / 0.
- DS41-shape op tests on the resident runner (8x4, the 5120 model held), one process: test_ckv_bfp4_rows,
  woa/test_gmm_concat_out, woa/test_gmm_fork_nsub, woa/test_woa_fork_bank, test_mhc_post_fast, test_mhc_post_v2,
  test_mhc_post_ports_beyond, packed/test_gather_engine_op, test_sdpa_resync, test_indexer_resync and
  packed/test_ring_ranges_ops. 26 passed, 3 failed:
  - woa/test_woa_fork_bank `test_grouped_matmul_bank_refusals`: "Regex pattern did not match". The expect_error
    pattern has parentheses, which the regex reads as a group. The same text is in HEAD's legacy test, so this is not
    new. The copy's test escapes them; it passed on the rerun (12 passed).
  - test_indexer_resync: my rename of the fork's test function. Fixed: the copy's tests use `ring_indexer_score`
    throughout. The rerun then reaches its fork case and stops at `TT_FATAL: q_chunk_size 64 must divide Sq 160`.
  - packed/test_ring_ranges_ops: `TT_FATAL T % chunk_global == 0`.
  The last two need the 8192 chunk: their case builders assume Sq 256 and T = 65536. The validations that refuse
  them are unchanged in the copy (indexer_score_device_operation.cpp:201 and :709 are the legacy fork's lines), and
  the runner held the 5120 model. They go with the 8192 check below.
- No fork regression suites (owner, this box). The copied source.yaml files are not re-recorded.
- pre-commit on every file changed: pass. The 4 large-file hits are orchestrator ledger files (dashboard, PL.1 / PL.3
  JSON), not this step's.

## For the next step

- The 8192 bit check (bt_cc1_8192 / bt_cc1_8192_decode) of this tree is not run. The packed path is the one that
  exercises the deleted doc probes (MAX_BUFS / RANGES / LANE_KV / ONE_RING / owned_keys.on), chunk_program's glued
  kinds, layer_send, gather_engine and the lane options of sparse_sdpa / ring_indexer_score. Run it before DS.4 (as
  DS.2P did for DS.2), together with packed/test_ring_ranges_ops at BRINGUP_CHUNK=8192.
- fork_calls.json must be captured again (B7): DS.2's capture has no fabric_reduce_scatter / chunk_program /
  layer_send / gather_engine call (DS41-476), and it names the old ops.

## Gate (DS.3 --check, final code)

`gate DS.3 --check`: **PASS** (378 s).

- test_determinism and test_cross_branch ran in one process on the resident runner.
  - test_determinism: PASS (determinism_max_abs_diff 0).
  - test_cross_branch vs bt_cc1_5120: **0 of 91 entries differ**, repeat mismatch 0.
- test_tree_imports: PASS (tree_import_errors 0).
