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
