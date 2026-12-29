// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine {

// unified_routed_expert_moe, routed_expert_rms_norm and combine as one program: combine takes each
// expert's rows as soon as the experts have written them, and normalizes them as it untilizes.
ttnn::Tensor routed_expert_combine(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& dispatched_metadata,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const std::vector<ttnn::Tensor>& up_projs,
    const std::vector<ttnn::Tensor>& down_projs,
    const std::vector<ttnn::Tensor>& norm_scales,
    float epsilon,
    uint32_t max_dispatched_tokens_per_expert,
    uint32_t dispatch_group_size,
    uint32_t num_experts_per_tok,
    uint32_t seq_len_per_chip,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config,
    unified_routed_expert_ffn::RoutedExpertActivation activation =
        unified_routed_expert_ffn::RoutedExpertActivation::ReluSquared,
    uint32_t cluster_axis = 0,
    uint32_t num_links = 1,
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear);

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine
