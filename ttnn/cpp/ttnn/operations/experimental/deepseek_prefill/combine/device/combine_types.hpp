// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>

namespace ttnn::operations::experimental::deepseek_prefill::combine {

struct CombineParams {
    uint32_t dispatch_group_size;
    uint32_t experts_per_chip;
    uint32_t num_experts_per_tok;
    uint32_t seq_len_per_chip;
    std::optional<uint32_t> axis;
    uint32_t num_links;
    tt::tt_fabric::Topology topology;
    MemoryConfig output_mem_config;
    CoreRangeSet worker_core_range_set;
    bool init_zeros;
    bool use_l1_small_for_semaphores = false;
    bool use_fp8_combine = false;
    // RMSNorm each expert's rows while untilizing them (CombineInputs::norm_scales).
    std::optional<float> norm_epsilon;
    // Cores of the same program that report each written expert; 0: the buffer is complete at launch.
    uint32_t num_expert_writers = 0;

    static constexpr auto attribute_names = std::forward_as_tuple(
        "dispatch_group_size",
        "experts_per_chip",
        "num_experts_per_tok",
        "seq_len_per_chip",
        "axis",
        "num_links",
        "topology",
        "output_mem_config",
        "worker_core_range_set",
        "init_zeros",
        "use_l1_small_for_semaphores",
        "use_fp8_combine",
        "norm_epsilon",
        "num_expert_writers");

    auto attribute_values() const {
        return std::forward_as_tuple(
            dispatch_group_size,
            experts_per_chip,
            num_experts_per_tok,
            seq_len_per_chip,
            axis,
            num_links,
            topology,
            output_mem_config,
            worker_core_range_set,
            init_zeros,
            use_l1_small_for_semaphores,
            use_fp8_combine,
            norm_epsilon,
            num_expert_writers);
    };
};

struct CombineInputs {
    ttnn::Tensor dispatched_buffer;
    ttnn::Tensor dispatched_metadata;
    ttnn::Tensor expert_token_counts;
    ttnn::Tensor expert_region_offsets;
    // One [1, hidden] scale per local expert, or empty without a norm.
    std::vector<ttnn::Tensor> norm_scales;
};

// Where the routed experts report to combine: semaphore e of every core counts the writers done with local expert e.
struct ExpertDoneTargets {
    std::vector<CoreCoord> cores;
    std::vector<uint32_t> semaphore_ids;
};

}  // namespace ttnn::operations::experimental::deepseek_prefill::combine
