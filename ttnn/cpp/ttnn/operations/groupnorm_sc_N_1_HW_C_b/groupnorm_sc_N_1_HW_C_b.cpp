// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_sc_N_1_HW_C_b.hpp"

#include "device/groupnorm_sc_N_1_HW_C_b_device_operation.hpp"

namespace ttnn {

Tensor groupnorm_sc_N_1_HW_C_b(
    const Tensor& input_tensor,
    int64_t num_groups,
    const std::optional<Tensor>& gamma,
    const std::optional<Tensor>& beta,
    double eps,
    bool in_place,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    // The support contract is checked before the framework allocates the output; the plan (the Python's last
    // refusal) is solved in the program key, before any program is built.
    const auto params = operations::groupnorm_sc_N_1_HW_C_b::check_support(
        input_tensor, num_groups, gamma, beta, eps, in_place, memory_config);
    TT_FATAL(
        !(in_place && output_tensor.has_value()),
        "groupnorm_sc_N_1_HW_C_b: output_tensor cannot be combined with in_place=True (the output is the input)");
    return ttnn::prim::groupnorm_sc_N_1_HW_C_b(input_tensor, gamma, beta, output_tensor, params);
}

}  // namespace ttnn
