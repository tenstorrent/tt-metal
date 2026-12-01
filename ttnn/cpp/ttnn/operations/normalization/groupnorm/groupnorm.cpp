// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm.hpp"

#include "device/groupnorm_device_operation.hpp"

namespace ttnn {

Tensor group_norm(
    const Tensor& input_tensor,
    int num_groups,
    float epsilon,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    bool inplace,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<DeviceComputeKernelConfig>& /*compute_kernel_config*/,
    const std::optional<Tensor>& output_tensor) {
    namespace gn = operations::normalization::group_norm;
    TT_FATAL(num_groups > 0, "num_groups must be greater than 0");
    // The support contract is checked before the output is allocated; the plan is solved in the program key.
    auto params = gn::check_support(input_tensor, num_groups, weight, bias, epsilon, inplace, memory_config);
    TT_FATAL(
        !(inplace && output_tensor.has_value()),
        "group_norm: output_tensor cannot be combined with inplace=True (the output is the input)");
    // The planner takes the output's own bytes off the budget itself, so the budget is measured before the prim
    // allocates the output.
    params.l1_budget = gn::l1_budget_before_output(input_tensor, output_tensor);
    return ttnn::prim::group_norm(input_tensor, weight, bias, output_tensor, params);
}

}  // namespace ttnn
