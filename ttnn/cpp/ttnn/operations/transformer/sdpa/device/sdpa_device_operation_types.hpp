// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/windowed_mode.hpp"
#include <optional>

namespace ttnn::prim {

struct SDPAParams {
    std::optional<float> scale;
    tt::tt_metal::MemoryConfig output_mem_config;
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config;
    bool is_causal = false;
    std::optional<int64_t> chunk_start_idx;        // Chunked legacy: scalar offset, part of program cache key
    std::optional<Tensor> chunk_start_idx_tensor;  // Chunked flexible: device tensor [1] int32, read at runtime
    DeviceComputeKernelConfig compute_kernel_config;
    bool use_mla = false;
    std::optional<uint32_t> head_dim_v;
    std::optional<uint32_t> sliding_window_size;
    // Windowed (block-diagonal) attention: in any mode but None, the mask is synthesized on-device from
    // the cu_window_seqlens tensor instead of being read from attn_mask. Causal when is_causal is set.
    WindowedMode windowed_mode = WindowedMode::None;
    // Global row index of Q row 0, when Q is a sequence-parallel shard of a longer sequence. Q and the
    // output are addressed locally; cu_window_seqlens and K/V stay global, so the mask generator offsets
    // Q by this to find the right windows. 0 means Q spans the whole sequence (the unsharded case).
    uint32_t windowed_q_token_offset = 0;
    // Chunked/paged geometry overrides (shared with paged decode). See
    // ttnn::operations::transformer::PagedCacheGeometryOverride.
    ttnn::operations::transformer::PagedCacheGeometryOverride paged_cache_geometry;
    bool output_concat_heads = false;
    // Fused QKV input (nonzero: the number of Q heads): q = k = v is one [B, 1, S, (nqh + 2 * nkvh) * DH] tensor with
    // the Q, K and V heads side by side (a fused QKV projection's output), read in place.
    uint32_t fused_qkv_num_heads = 0;
    uint32_t fused_qkv_num_kv_heads = 0;
};

struct SDPAInputs {
    Tensor q;
    Tensor k;
    std::optional<Tensor> v;
    std::optional<Tensor> attn_mask;
    std::optional<Tensor> page_table;
    // Mirrors SDPAParams::chunk_start_idx_tensor so ProgramDescriptor buffer bindings can patch cache hits.
    std::optional<Tensor> chunk_start_idx_tensor;
    std::optional<Tensor> attention_sink;
    // Cumulative window sequence lengths [num_windows + 1], int32/uint32, ROW_MAJOR. Present only in
    // windowed mode; the writer builds the block-diagonal mask from it.
    std::optional<Tensor> cu_window_seqlens;
    // Windowed mode: 1-element int32/uint32 ROW_MAJOR tensor holding the Q shard's global row origin,
    // read by the writer at runtime. Present only when the caller wants a per-device offset under one
    // shared program; otherwise the scalar windowed_q_token_offset is used.
    std::optional<Tensor> windowed_q_token_offset_tensor;
    // [Bm, Hm, q chunks, k chunks] int32 or uint32, nonzero where that block of the dense attn_mask is not all masked.
    std::optional<Tensor> attn_mask_block_map;
};

// [B, NH, S, DH] logical shapes of Q, K and V: the tensors' own, or the heads of a fused QKV input.
inline std::array<ttnn::Shape, 3> sdpa_qkv_shapes(
    const SDPAParams& attrs, const Tensor& q, const Tensor& k, const std::optional<Tensor>& v) {
    if (attrs.fused_qkv_num_heads == 0) {
        return {q.logical_shape(), k.logical_shape(), v.value_or(k).logical_shape()};
    }
    const auto& f = q.logical_shape();
    const uint32_t nqh = attrs.fused_qkv_num_heads;
    const uint32_t nkv = attrs.fused_qkv_num_kv_heads;
    const uint32_t dh = f[3] / (nqh + 2 * nkv);
    return {ttnn::Shape({f[0], nqh, f[2], dh}), ttnn::Shape({f[0], nkv, f[2], dh}), ttnn::Shape({f[0], nkv, f[2], dh})};
}

}  // namespace ttnn::prim
