// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include <cstdint>
#include <optional>

namespace ttnn::transformer::bringup::ds41 {

enum class SparseKVFormat : uint8_t {
    BF16,
    FP8_E4M3,
    SCALED_FP8,
    // Bring-up fork option: bfloat4_b row records (K_DIM / 16 shared exponents, then K_DIM / 2 bytes of sign-magnitude
    // nibbles, value 2i in the low nibble of byte i: the bytes of a bfloat4_b tile row) in a uint8 ROW_MAJOR kv, plus a
    // bf16 kv_window for the first k_chunk of the index list (see sparse_sdpa below).
    ROW_BFP4,
    // Bring-up fork option: bfloat8_b row records (K_DIM / 16 shared exponents twice, then K_DIM sign-magnitude bytes)
    // in a uint8 ROW_MAJOR kv, every index a window row (TOPK == k_chunk; a window-only layer).
    ROW_BFP8,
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
// kv_format ROW_BFP4 (bring-up fork option, deepseek_v41_flash_d_p 4-bit compressed KV): kv is [B,1,T,320] uint8
// ROW_MAJOR bfloat4_b row records (K_DIM 512: the 32 shared exponents twice, then 256 bytes of nibbles; written by
// ttnn.bringup.ds41.ckv_bfp4) and kv_window [1,1,Tw,K_DIM] bf16 ROW_MAJOR. The index list is [window k_chunk | top-k]:
// its first k_chunk ids index kv_window (valid ids first, a sentinel tail), the rest index kv (their own sentinel tail;
// none valid is allowed). A top-k chunk's rows are gathered by plain NoC reads into a row-major bfloat4_b block
// (exponents | nibbles) that the unpacker turns into bfloat4_b K tiles (one UNPACR a face row, datacopy, pack): no
// data-movement RISC byte work, no scale multiply; the window chunk is tilized in bf16 as with BF16. bf16 q only; K_DIM
// 512; not with block_cyclic. kv_window may instead be [1,1,Tw,576] uint8 bfloat8_b row records (the
// 32 shared exponents twice, then 512 sign-magnitude bytes; ttnn.bringup.ds41.ckv_bfp4(dtype=bfloat8_b)): the window
// chunk is then read like the top-k chunks into bfloat8_b K tiles.
//
// kv_format ROW_BFP8 (bring-up fork option, a window-only layer): kv is [1,1,T,576] uint8 bfloat8_b row records, the
// index list is the window only (TOPK == k_chunk); read as the bfloat8_b window above.
//
// attention_sink: optional [1,1,1,H] unpadded interleaved ROW_MAJOR BF16 tensor in DRAM.
// Like classic SDPA, the sink is multiplied by scale and contributes only to the softmax denominator.
// DeepSeek-V4 stores sinks in the already-scaled logit domain: pass model_sink / scale (scale != 0),
// reshaped to [1,1,1,H], so the denominator receives exp(model_sink), not exp(scale * model_sink).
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
    const std::optional<ttnn::Tensor>& kv_window = std::nullopt,
    // Bring-up fork option (deepseek_v41_flash_d_p FIX.15): the worker grid (sub_core_grids, or the first sub-device's
    // cores) cut to the rectangle (0, 0) .. (max_grid.x - 1, max_grid.y - 1).
    std::optional<tt::tt_metal::CoreCoord> max_grid = std::nullopt,
    // Bring-up fork option (deepseek_v41_flash_d_p PB.3A, packed prefill; default none = the source program): each
    // device reads its own kv, kv_lanes[kv_lane_of_chip[row-major chip index]] (same shape / dtype / memory config
    // as kv); kv itself is then ignored. One program per device (only the kv address differs).
    const std::optional<std::vector<ttnn::Tensor>>& kv_lanes = std::nullopt,
    const std::optional<std::vector<uint32_t>>& kv_lane_of_chip = std::nullopt,
    // PB.9G (deepseek_v41_flash_d_p, chip-aligned packed lanes; needs kv_lanes): kv_lane_of_chip is a runtime value
    // (not in the program's key): any lane map reuses the program. Default false (the map is hashed).
    bool kv_lane_map_runtime = false,
    // Bring-up fork option (deepseek_v41_flash_d_p SP.2, an A/B switch): false = no KV staging, any kv format.
    // Default true (the source's plan decides).
    bool kv_staging = true);

}  // namespace ttnn::transformer::bringup::ds41
