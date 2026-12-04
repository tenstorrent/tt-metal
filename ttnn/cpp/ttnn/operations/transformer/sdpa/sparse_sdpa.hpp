// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"
#include <cstdint>
#include <optional>

namespace ttnn::transformer {

enum class SparseKVFormat : uint8_t {
    BF16,
    FP8_E4M3,
    SCALED_FP8,
};

// The sparse family's default recipe for fp8 inputs (sparse_sdpa: an fp8 q or kv; sparse_sdpa_msa: an fp8 q). fp8
// rows tilize through the DEST, so every fp8 recipe runs on a 32-bit DEST; STANDARD keeps its BF16 scores and P and
// FP32 O / l, and accumulates in FP32 DEST. Relative L2 error against an FP64 reference (BH, 80 cores, S160, top-2048,
// k_chunk 128): synthetic GLM-5.3 / Kimi K3.1 (scaled FP8) / Kimi FP8_E4M3: STANDARD 1.49 / 1.49 / 1.52%, BALANCED
// 0.30 / 0.30 / 0.46%, the previous main kernel (#67681: HiFi2, approximate exp, BF16 state) 1.80 / 1.80 / 1.79%; real
// layer inputs (GLM-5.3 layer 10, Kimi K3.1 layer 11 traces): STANDARD 3.63 / 0.81 / 1.99%, BALANCED 0.37 / 0.15 /
// 1.86%, main 4.01 / 1.22 / 2.14%. STANDARD is at or below main's error in every case and 7-45% faster than BALANCED
// (GLM-5.3 661 -> 611 us, Kimi K3.1 932 -> 641 us, Kimi FP8 624 -> 537 us synthetic; main 597 / 614 / 539 us);
// precision=BALANCED or ACCURATE buys 3-10x less error.
inline constexpr SDPAPrecision kSparseFp8Precision = SDPAPrecision::STANDARD;

// A paged latent cache read in place (paged_kv): kv is [max_blocks, 1, 32, K_DIM] BF16 TILE, one 32-token block per
// page row; token id's block is slot_block0 + id / 32 (an identity page table from the user's first block), and ids at
// or past blocks_per_seq * 32 read as zero keys. The index rows must come in `pool`-token pools: below the first
// sentinel every pool-aligned row position starts `pool` consecutive ids whose first is pool-aligned (the DSA indexer's
// pool expansion), so a pool is `pool` rows of one 16-row tile face. Not validated per element. slot_block0 is a
// runtime value (a new user reuses the program); blocks_per_seq and pool are part of the program.
struct SparsePagedKV {
    uint32_t slot_block0 = 0;
    uint32_t blocks_per_seq = 0;
    uint32_t pool = 4;
};

// Sparse MLA prefill (DeepSeek DSA), Blackhole single-chip.
//   q       [1, H, S, K_DIM] bf16 or fp8_e4m3 ROW_MAJOR  (H = head count, any multiple of 32; K_DIM = head
//                                                          dim, e.g. 576)
//   kv      [1, 1, T, K_DIM] bf16 or fp8_e4m3 ROW_MAJOR  (K = full K_DIM, V = kv[..., :v_dim]; fp8 halves
//                                                          the K-gather bytes, tilized in-op to bfp8_b), or a
//           packed scaled-FP8 row described below
//   indices [1, 1, S, TOPK] uint32 ROW_MAJOR (0xFFFFFFFF = masked; sentinels are a contiguous tail)
//   v_dim   width of V (leading v_dim cols of the K_DIM-wide cache); the output width.
//   kv_format explicitly identifies the KV representation and must agree with its dtype and logical width.
// Returns BF16 row-major output of shape [1, H, S, v_dim] for either Q dtype.
// (K_DIM is taken from q/kv; scale defaults to K_DIM**-0.5.)
//
// cache_batch_idx: when set, kv is a shared [B, 1, T, K_DIM] cache and this selects the batch slot to attend
// to (indices are page ids within that slot). kv may then also be ND-sharded across DRAM banks. The value is
// a dynamic runtime arg, so changing the slot (or the cache length T) does not recompile the kernels.
//
// block_cyclic_sp_axis / block_cyclic_chunk_local: when both set, `indices` are NATURAL token positions but kv
// is stored block-cyclic across an SP-sharded cache (the DeepSeek chunked-prefill KVPE cache). The gather
// kernels remap each index natural -> physical page on the fly, so the caller does NOT need to reorder kv back
// to natural order. Both must be set together.
//   block_cyclic_sp_axis    : the MESH axis the cache was striped over. `sp` is read from mesh shape on that
//                             axis (the op derives it, so a caller cannot pass an sp inconsistent with the
//                             device); T % sp == 0 required.
//   block_cyclic_chunk_local: the per-shard chunk length (chunk_size_global / sp). Cross-checked at the entry
//                             against q's per-chip seq length: must equal q_isl or tp*q_isl (tp = mesh/sp),
//                             the only two values it can legally take (post-reshard q is sliced by tp).
//   block_cyclic_cache_tp_sharded : true = the cache is striped across ALL sp*tp devices (linear chip = sp_coord*tp
//                             + tp_coord), so stripes = sp*tp and per-stripe chunk = chunk_local/tp.
//
// attention_sink: optional [1,1,1,H] unpadded interleaved ROW_MAJOR BF16 tensor in DRAM.
// Like classic SDPA, the sink is multiplied by scale and contributes only to the softmax denominator.
// DeepSeek-V4 stores sinks in the already-scaled logit domain: pass model_sink / scale (scale != 0),
// reshaped to [1,1,1,H], so the denominator receives exp(model_sink), not exp(scale * model_sink).
//
// precision: the numerics recipe (sdpa_config.hpp). Default: STANDARD for BF16 q and kv, and kSparseFp8Precision
// (STANDARD) with an fp8 q or kv (FP8_E4M3 or SCALED_FP8), which runs the recipe on a 32-bit DEST; fp8 accepts
// STANDARD, BALANCED and ACCURATE (not FAST). compute_kernel_config is accepted and ignored (one deprecation warning).
//
// Producer preconditions (NOT validated per-element): sentinels are a contiguous tail, every row has >= 1
// valid key, and all non-sentinel indices are < T.
//
// Scaled FP8 cache: pass SparseKVFormat::SCALED_FP8 and one byte-addressed fp8_e4m3 tensor with each token row packed
// as [v_dim FP8 latent bytes | v_dim/128 FP32 scales | K_DIM-v_dim BF16 RoPE values]. For the DSA 512+64 geometry this
// is 656 logical bytes. Sparse gather writes each selected packed row once into a shared L1 allocation; compute reads
// aliased FP8-latent and BF16-RoPE views and applies the scales while tilizing. Every scale must be a power of two from
// 2^-23 to 2^7 (per_token_cast_to_fp8 with round_scale_to_power_of_two=True, block max |x| at most 57344). The op
// does not check this; other scales give incorrect output.
ttnn::Tensor sparse_sdpa(
    const ttnn::Tensor& q,
    const ttnn::Tensor& kv,
    const ttnn::Tensor& indices,
    uint32_t v_dim,
    SparseKVFormat kv_format,
    std::optional<float> scale = std::nullopt,
    uint32_t k_chunk_size = 128,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    std::optional<uint32_t> cache_batch_idx = std::nullopt,
    std::optional<uint32_t> block_cyclic_sp_axis = std::nullopt,
    std::optional<uint32_t> block_cyclic_chunk_local = std::nullopt,
    bool block_cyclic_cache_tp_sharded = false,
    const std::optional<ttnn::Tensor>& attention_sink = std::nullopt,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt,
    std::optional<SparsePagedKV> paged_kv = std::nullopt,
    std::optional<SDPAPrecision> precision = std::nullopt);

}  // namespace ttnn::transformer
