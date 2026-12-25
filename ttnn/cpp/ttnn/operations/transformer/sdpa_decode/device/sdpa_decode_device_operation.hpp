// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <optional>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

#include "sdpa_decode_device_operation_types.hpp"

namespace ttnn::prim {

/******************************************************************************
 *                   Tree Reduction Helpers (Host-side)                       *
 ******************************************************************************/

constexpr uint32_t MAX_TREE_REDUCTION_ROUNDS = 6;  // Supports up to 2^6 = 64 cores

struct TreeReductionParams {
    uint32_t num_rounds = 0;                                 // ceil(log2(num_cores))
    bool is_root = false;                                    // final reducer (core 0)
    uint32_t parent_core_in_group = 0;                       // UINT32_MAX if root
    uint32_t send_at_round = 0;                              // UINT32_MAX if root
    uint32_t children_per_round[MAX_TREE_REDUCTION_ROUNDS];  // UINT32_MAX if no child
};

// Binary tree reduction: core 0 is root, vid = (N-1) - core_id for tree structure
inline TreeReductionParams get_tree_reduction_params(uint32_t core_id, uint32_t N) {
    TreeReductionParams p{};
    std::fill_n(p.children_per_round, MAX_TREE_REDUCTION_ROUNDS, UINT32_MAX);
    p.parent_core_in_group = p.send_at_round = UINT32_MAX;

    if (N <= 1) {
        p.is_root = true;
        return p;
    }

    uint32_t vid = (N - 1) - core_id;
    p.num_rounds = 32 - __builtin_clz(N - 1);  // ceil(log2(N))
    p.is_root = (core_id == 0);

    // Find children: at round r, vid receives from (vid - 2^r) if vid's low (r+1) bits are all 1
    for (uint32_t r = 0; r < p.num_rounds; r++) {
        uint32_t mask = (2u << r) - 1;
        if ((vid & mask) == mask) {
            uint32_t child_vid = vid - (1u << r);
            if (child_vid < N) {
                p.children_per_round[r] = (N - 1) - child_vid;
            }
        }
    }

    // Find parent: send at round = trailing 1s in vid; parent_vid = vid + 2^round
    if (!p.is_root) {
        uint32_t trailing_ones = __builtin_ctz(~vid);
        uint32_t parent_vid = vid + (1u << trailing_ones);
        // If parent_vid >= N (non-power-of-2), orphan sends to root (core 0)
        p.parent_core_in_group = (parent_vid < N) ? (N - 1) - parent_vid : 0;
        p.send_at_round = trailing_ones;
    }

    // Root collects orphans: cores whose natural parent_vid >= N
    if (p.is_root) {
        for (uint32_t c = 1; c < N; c++) {
            uint32_t cv = (N - 1) - c;
            uint32_t t = __builtin_ctz(~cv);
            if (cv + (1u << t) >= N && p.children_per_round[t] == UINT32_MAX) {
                p.children_per_round[t] = c;
            }
        }
    }
    return p;
}

struct SdpaDecodeDeviceOperation {
    using operation_attributes_t = SdpaDecodeParams;
    using tensor_args_t = SdpaDecodeInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value);

    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);
};

Tensor sdpa_decode(
    const Tensor& input_tensor_q,
    const Tensor& input_tensor_k,
    const std::optional<const Tensor>& input_tensor_v,
    const std::optional<const Tensor>& cur_pos_tensor,
    const std::optional<const Tensor>& page_table_tensor,
    const std::optional<const Tensor>& attn_mask,
    const std::optional<const Tensor>& attention_sink,
    bool is_causal,
    bool paged_attention,
    const std::vector<uint32_t>& cur_pos,
    std::optional<float> scale,
    std::optional<uint32_t> sliding_window_size,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<ttnn::operations::transformer::SDPAProgramConfig>& program_config,
    ttnn::DeviceComputeKernelConfig compute_kernel_config,
    uint32_t k_chunk_size,
    std::optional<bool> share_cache,
    std::optional<bool> use_mla,
    std::optional<uint32_t> head_dim_v,
    std::optional<ttnn::operations::transformer::PagedCacheGeometryOverride> paged_cache_geometry = std::nullopt,
    std::optional<uint32_t> cache_position_modulo = std::nullopt,
    uint32_t spec_multi_pos_tiles = 0,
    uint32_t spec_pack_heads = 0,
    // Optional preallocated softmax-statistics output (see sdpa_decode_stats_spec). When given,
    // return_stats is set and the op writes the per-(batch, q head) M and L into it in place.
    const std::optional<Tensor>& stats_output = std::nullopt);

// Spec of the softmax-statistics tensor written when SdpaDecodeParams::return_stats is set.
//   logical shape [1, B, num_q_heads, 64], TILE layout, BFLOAT16, DRAM interleaved
//   (padded to [1, B, round_up(num_q_heads, 32), 64]: two 32x32 tiles side by side per
//   (batch, 32-head tile)). For batch row b and q head h:
//     stats[0, b, h, 0]  = M = max_j s_j   (raw UNSCALED q.k logit, as the kernel keeps it)
//     stats[0, b, h, 32] = L = sum_j exp(scale * (s_j - M))
//   taken on the tree-root core after the cross-core reduction, BEFORE normalisation and
//   EXCLUDING any attention sink. Effective log-sum-exp: LSE = scale * M + ln(L).
//   Only columns 0 and 32 are meaningful (columns 1..15 / 33..47 carry kernel scratch, the rest
//   are never written). Rows of skipped users (cur_pos == -1) are not written.
// B and num_q_heads follow compute_output_specs: B = page_table rows (per shard when the page
// table is sharded) in paged mode, K batch otherwise; num_q_heads = Q logical dim 2.
tt::tt_metal::TensorSpec sdpa_decode_stats_spec(
    const Tensor& input_tensor_q, const Tensor& input_tensor_k, const std::optional<const Tensor>& page_table_tensor);

}  // namespace ttnn::prim
