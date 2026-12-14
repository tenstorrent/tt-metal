# ttnn.bringup.ds41.sparse_sdpa

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/sdpa` (it stays for glm53 and xing40); only sparse_sdpa (and its kv-lanes device op) of the SDPA family @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_sparse_sdpa`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: Every other device op of the family and their factories and kernels (sdpa, chunked, joint, ring_joint, exp_ring_joint, ring_distributed, sparse_ring_sdpa, sparse_sdpa_msa, ring_mla / flash_mla: 88 files), their bindings and API files (sdpa.*, sparse_ring_sdpa.*, sparse_sdpa_msa.*), the ring_mla / narrow-V unit tests, the other models' cases, and the stock SDPA entries of tests/source.yaml (its sparse_sdpa entries stay; the baseline is to be re-recorded). Left: the sparse_sdpa options DS41 does not pass (FP8_E4M3 / SCALED_FP8 formats, high_precision / fp32_output / fp32_scores / bf16_probs, block_cyclic_*, cache_batch_idx): they share the kernels' compile-time arg positions; a later cleanup.
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/sdpa`.

### kernel_lib copies (MT.1)
- What: the compute kernel includes ds41/common/kernel_lib/tilize_helpers.hpp (ds41_compute_kernel_lib::tilize); the writer keeps main's reduce_helpers_dataflow.hpp (calculate_and_prepare_reduce_scaler is identical on main).
- Why: OWNER 2026-12-07, self-contained model PR: the ds41 ops must not depend on kernel_lib content that differs from main (ds41/common/kernel_lib/README.md). Same code, same calls in the same order: no behaviour change.
- Needed by: deepseek_v41_flash_d_p MT.1
- Files: device/kernels/compute/sparse_sdpa_compute.cpp

### API port after the merge of main 05a10441d31 (LLK Srcs -> p_srcs::, #65815)
- What: the bare `SrcA` / `SrcB` operands of `TT_OP_UNPACR` / `TTI_UNPACR` / `TT_OP_UNPACR_NOP` in
  `device/kernels/compute/sparse_sdpa_compute.cpp` (row-unpack init) and `sparse_sdpa_fused_dequant.hpp` (fused
  dequant unpack) are `p_srcs::SrcA` / `p_srcs::SrcB`, exactly main's port of the stock sparse_sdpa kernel in
  6d5c6dca6d6 (#65815: the unscoped `enum Srcs` became the scoped constants `struct p_srcs`). Same encoding values
  (SrcA 0, SrcB 1): behaviour unchanged.
- Why: the kernels no longer JIT-compile after the merge (the names left namespace ckernel).
- Needed by: deepseek_v41_flash_d_p MG.1 (merge of green main d51c8e8e72d)
- Files: device/kernels/compute/sparse_sdpa_compute.cpp, device/kernels/compute/sparse_sdpa_fused_dequant.hpp

### Synced to main's sparse_sdpa @ 05a10441d31 (SP.1)
- What: main's sparse SDPA since d8954a394ca taken whole: #67681 (68f31bef11c: BF16 row-major output, normalize
  straight from DEST without a sink, QK / softmax / PV / SALAD batched over DEST columns, the softmax exp on MATH when
  one query group fits DEST, the first Q fetch split between reader and writer, gather requests as a struct, plan
  split-K first), #67925 (0b387d74f4d: KV staging of hot blocks in free L1, scaled-FP8 kv), #68789 (96c72f931fc),
  #68547 (e4a137a259f: more staged KV, a faster plan, the plan in the program key), and the cleanups #67593 / #68630
  (alignments from the op's device), #65815 (p_srcs). Method: `git archive 05a10441d31` of the stock folder ->
  fork_op.rewrite + isolate_namespaces (as DS.3) -> a 3-way merge (base d8954a394ca) of this fork's deltas, the
  conflicts resolved by hand. Namespace fix: main's new `sparse_sdpa::tuning` (sparse_sdpa_tuning.hpp) stays
  un-nested (kernel-only constants, as `sparse_sdpa::`).
- Kept (the fork's deltas, ported onto main's kernels): ROW_BFP4 / ROW_BFP8 row records and their unpacker
  conversion, kv_window (bf16 rows, bfloat8_b records or blocks) with `[window | top-k]` lists (WINDOW_VALID in the
  control message, a `window` word in main's gather request struct), KV_WINDOW (BF16), kv_lanes / kv_lane_of_chip /
  kv_lane_map_runtime, max_grid, the MT.1 tilize include (ds41/common/kernel_lib), the window address after the
  fixed common args. Main's QK / PV take the K CB as a template argument (the no-mop matmul's replay length is an
  immediate): the fork unpacks K from the chunk's CB chosen at run time (cb_k_in / cb_k4 / cb_k8) and gives MATH
  cb_k_in's geometry (every K CB holds full 32x32 tiles: the same replay), in `blocked_matmul_and_pack_at` /
  `qk_field` (`in1_unpack_cb`, `k_rt`); the fork's full_tiles matmul variant in sdpa_streaming_common.hpp is gone.
- Dropped: the precision-only options high_precision, fp32_output, fp32_scores, bf16_probs (no caller since FIX.8;
  main rewrote the softmax / normalize paths they patched) and their test (tests/unit/test_sparse_sdpa_high_precision.py).
  The output is BF16 for every q (main).
- KV staging stays scaled-FP8 only (main's rule): the row-records path is per-query bound, not gather bound (SP.1
  probe: picks all inside one 1024-row block vs random picks over the history; results/SP.1_report.md).
- Bit identity: every probe case's output equals the committed fork's byte for byte (8x4, ROW_BFP4 + bf16 window at
  131k / 1M histories, kv_lanes, window-only BF16).
- Measured: README "Measured" (SP.1): -3.3 to -4.0 % a compressed-layer call, -1.4 % a window-only call.
- Needed by: deepseek_v41_flash_d_p SP.1 (OWNER 2026-12-14)
- Files: device/kernels/{sparse_sdpa_common.hpp, sparse_sdpa_tuning.hpp (new), compute/sparse_sdpa_compute.cpp,
  compute/sparse_sdpa_fused_dequant.hpp, compute/compute_streaming.hpp, compute/sdpa_streaming_common.hpp,
  dataflow/sparse_sdpa_reader.cpp, dataflow/sparse_sdpa_writer.cpp, dataflow/sparse_sdpa_gather.hpp},
  device/sparse_sdpa_device_operation{.cpp,.hpp,_types.hpp}, device/sparse_sdpa_program_factory.cpp,
  sparse_sdpa{.cpp,.hpp}, sdpa_nanobind.cpp, README.md; tests/unit/test_sparse_sdpa_high_precision.py removed.

### ROW_BFP4 records as a format of main's KV staging; max_grid as main's sub_core_grids (SP.2)
- What: (1) the ROW_BFP4 record gather (`gather_bfp4_records`) takes main's `KvStage` and reads a pick inside a staged
  block from its staged copy (a record = a kv page = a staged slot), the rest from DRAM, as main's
  `trid_ring_gather_staged`; the host plan (`select_plan`) stages for any kv gathered row by row from its pages
  (`OpDims::stage_row_bytes`: scaled FP8 as before, ROW_BFP4 records), main's sampler / planner / cost model / copy /
  per-pick table unchanged; the sampler reads the top-k part of a `[window | top-k]` list (`window_keys`); the K FIFO
  depth sweep stays scaled-FP8 only (ROW_BFP4 has one fixed FIFO). (2) `max_grid` left the device op (params, hash,
  `sparse_sdpa_worker_grid`): the host API cuts main's `sub_core_grids` (or the first sub-device's cores) to the
  rectangle and passes it as `sub_core_grids` (the same program). (3) `kv_staging` (default True = main's plan): False
  stages nothing, any format (an A/B switch; the model's SDPA_KV_STAGING).
- Why: OWNER 2026-12-14 (agent rule 24): the fork = main + thin deltas, every DS41 feature an extension of main's own
  path; no "staging off for our format" special case.
- Measured (SP.2 probe, 8x4, device ms a call, slowest chip): the model's real picks (layer 2, 4x2k lanes,
  tests/perf/test_sp2_model_probe.py): in the chunk 0.5679 -> 0.4414 (-22 %) at 131k, 0.5665 -> 0.5444 (-4 %) at 1M.
  Synthetic picks spread over a dense table (tests/perf/test_sp2_sdpa_probe.py): c131k +3.1 %, c1m +8.1 %, lanes131k
  +5.1 %, lanes1m +8.8 %, hot131k (every pick in one block) +3.1 %. kv_staging=False is SP.1's committed fork byte for
  byte and in time (c131k 0.4171 vs 0.4162, c1m 0.4129 vs 0.4125, lanes 0.4092 / 0.4092 vs 0.4109 / 0.4122,
  window-only 0.1949 vs 0.1954). Outputs bit-identical on / off (results/SP.2_report.md).
- Needed by: deepseek_v41_flash_d_p SP.2 (OWNER 2026-12-14)
- Files: device/kernels/dataflow/{sparse_sdpa_gather.hpp, sparse_sdpa_reader.cpp, sparse_sdpa_writer.cpp},
  device/sparse_sdpa_program_factory.cpp, device/sparse_sdpa_device_operation{.cpp,.hpp,_types.hpp},
  sparse_sdpa{.cpp,.hpp}, sdpa_nanobind.cpp, README.md.
