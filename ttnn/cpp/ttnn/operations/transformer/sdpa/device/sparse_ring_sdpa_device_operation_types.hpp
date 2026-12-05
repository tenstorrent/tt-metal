// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <optional>
#include <tuple>
#include <utility>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "ttnn/core.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/ring_attention_all_gather_async_device_operation_types.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"
#include "ttnn/operations/transformer/sdpa/device/ring_fusion.hpp"

namespace ttnn::prim {

struct SparseRingSDPAParams {
    std::optional<float> scale;
    std::size_t logical_n = 0;
    std::size_t ring_size = 0;
    tt::tt_metal::MemoryConfig output_memory_config;
    ttnn::operations::transformer::SDPAProgramConfig program_config;
    DeviceComputeKernelConfig compute_kernel_config;
    experimental::prim::RingAttentionAllGatherAsyncParams all_gather_operation_attributes;
    experimental::prim::RingAttentionAllGatherAsyncInputs all_gather_tensor_args;
    CoreCoord ccl_core_grid_offset;
    // Square mask block in tokens (one mask row per Q block, one column per K block): 64 or 128.
    uint32_t block_size = 64;
    // Q blocks per core per pass. nullopt: the largest count whose CBs fit L1.
    std::optional<uint32_t> q_blocks_per_pass = std::nullopt;
    // Head-group K/V chains: one core per head group reads each live piece of a shard and passes it to the group's
    // other cores, which then stream every live piece of every shard in every Q pass. Without them each core reads
    // only the pieces its own resident Q blocks keep, from DRAM: fewer bytes when there are many passes or sparse,
    // local masks. GQA needs them off.
    bool kv_chains = true;

    // We need a constructor, because all_gather_struct is not default initializable.
    SparseRingSDPAParams(
        std::optional<float> scale,
        std::size_t logical_n,
        std::size_t ring_size,
        tt::tt_metal::MemoryConfig output_memory_config,
        ttnn::operations::transformer::SDPAProgramConfig program_config,
        DeviceComputeKernelConfig compute_kernel_config,
        experimental::prim::RingAttentionAllGatherAsyncParams all_gather_operation_attributes,
        experimental::prim::RingAttentionAllGatherAsyncInputs all_gather_tensor_args,
        CoreCoord ccl_core_grid_offset,
        uint32_t block_size,
        std::optional<uint32_t> q_blocks_per_pass,
        bool kv_chains) :
        scale(scale),
        logical_n(logical_n),
        ring_size(ring_size),
        output_memory_config(std::move(output_memory_config)),
        program_config(std::move(program_config)),
        compute_kernel_config(compute_kernel_config),
        all_gather_operation_attributes(std::move(all_gather_operation_attributes)),
        all_gather_tensor_args(std::move(all_gather_tensor_args)),
        ccl_core_grid_offset(ccl_core_grid_offset),
        block_size(block_size),
        q_blocks_per_pass(q_blocks_per_pass),
        kv_chains(kv_chains) {}

    std::uint32_t get_q_chunk_size() const { return program_config.q_chunk_size; }

    std::uint32_t get_k_chunk_size() const { return program_config.k_chunk_size; }

    std::uint32_t block_tiles() const { return block_size / tt::constants::TILE_HEIGHT; }

    static constexpr auto attribute_names = std::forward_as_tuple(
        "scale",
        "logical_n",
        "ring_size",
        "compute_kernel_config",
        "program_config",
        "ccl_core_grid_offset",
        "all_gather_operation_attributes",
        "all_gather_tensor_args",
        "block_size",
        "q_blocks_per_pass",
        "kv_chains");
    auto attribute_values() const {
        return std::make_tuple(
            std::cref(scale),
            std::cref(logical_n),
            std::cref(ring_size),
            std::cref(compute_kernel_config),
            std::cref(program_config),
            std::cref(ccl_core_grid_offset),
            std::cref(all_gather_operation_attributes),
            std::cref(all_gather_tensor_args),
            std::cref(block_size),
            std::cref(q_blocks_per_pass),
            std::cref(kv_chains));
    }
};

// Q / K / V are sequence-sharded along the ring; the fused all-gather fills gathered_k / gathered_v.
//   block_mask    uint32 row-major [1, NH, nqb_pad, n_blocks_pad]: != 0 computes (local Q block, global K block)
//                 exactly; global block s * nb_pad + b is block b of shard s.
//   pooled_k / v  optional, tile, [1, NH, n_blocks_pad, DH]: per-block mean K / V. Present: dropped blocks enter the
//                 softmax as pooled entries. Absent: the softmax covers the kept blocks only.
//   block_counts  optional, uint32 row-major [1, 1, 1, n_blocks_pad]: real tokens per global block. Absent: the
//                 geometric lengths.
//   logical_n_tensor  optional, uint32 [1, 1, 1, 1] in DRAM: the logical length, read on device. Present: logical_n
//                 is ignored and leaves the program hash.
//   side_q / side_out / side_stats  optional, side_q and side_out together ("side" queries): side_q [1, NH, Ts, DH]
//                 tile in q's dtype, Ts a multiple of block_size: n_side = Ts / block_size extra Q blocks per head,
//                 after the local ones (mask rows nqb .. nqb + n_side - 1 of each head). Their attention over their kept
//                 blocks is not written to the output: side_out gets each row's softmax-normalized partial output and
//                 side_stats ([1, NH, Ts, 64] bf16) its running max (column 0, raw score units) and the sum it was
//                 normalized by (column 32; 2^-28 times the true sum, the exp headroom, the same in every partial).
//                 Without side_stats, side_out is [1, NH, Ts, DH + 64] with the two stats
//                 tiles after the output columns. Partials over disjoint key sets merge exactly as
//                 O = sum_s w_s O_s / sum_s w_s, w_s = l_s exp(scale (m_s - max_s m_s)). A block that keeps nothing
//                 writes zeros (l = 0).
struct SparseRingSDPAInputs {
    Tensor input_q;
    Tensor input_k;
    Tensor input_v;
    Tensor gathered_k;
    Tensor gathered_v;
    Tensor block_mask;
    std::optional<Tensor> pooled_k;
    std::optional<Tensor> pooled_v;
    std::optional<Tensor> block_counts;
    std::optional<Tensor> logical_n_tensor;
    std::optional<Tensor> side_q;
    std::optional<Tensor> side_out;
    std::optional<Tensor> side_stats;

    // The pooled route (Sol-Attn's correction for the dropped blocks) runs iff pooled K / V are given.
    bool pooled_route() const { return pooled_k.has_value(); }

    // Side Q blocks per head (0 without side_q).
    uint32_t side_blocks(uint32_t block_size) const {
        return side_q.has_value() ? static_cast<uint32_t>(side_q->logical_shape()[2]) / block_size : 0u;
    }

    uint32_t local_kv_seq_len() const { return static_cast<uint32_t>(input_k.logical_shape()[2]); }
};

// SparseRingSDPAResult holds one tensor, the attention output.
constexpr size_t SPARSE_RING_SDPA_OUTPUT_IDX = 0;
using SparseRingSDPAResult = Tensors;
using SparseRingSDPAResultSpec = std::vector<tt::tt_metal::TensorSpec>;

}  // namespace ttnn::prim
