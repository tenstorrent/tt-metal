// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tuple>
#include <vector>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm {

struct RoutedExpertRmsNormParams {
    float epsilon;
    ttnn::DeviceComputeKernelConfig compute_kernel_config;

    static constexpr auto attribute_names = std::forward_as_tuple("epsilon", "compute_kernel_config");
    auto attribute_values() const { return std::forward_as_tuple(epsilon, compute_kernel_config); }
};

struct RoutedExpertRmsNormInputs {
    Tensor y;
    Tensor expert_region_offsets;
    Tensor expert_token_counts;
    Tensor global_expert_idx_table;
    // One norm weight per local expert.
    std::vector<Tensor> gammas;
};

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm
