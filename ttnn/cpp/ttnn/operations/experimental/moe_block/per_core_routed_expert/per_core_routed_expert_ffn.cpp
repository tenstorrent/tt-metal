// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "per_core_routed_expert_ffn.hpp"

#include "device/per_core_routed_expert_ffn_device_operation.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

ttnn::Tensor per_core_routed_expert_moe(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const ttnn::Tensor& gate_proj,
    const ttnn::Tensor& up_proj,
    const ttnn::Tensor& down_proj,
    uint32_t max_dispatched_tokens_per_expert,
    const ttnn::Tensor& x_row_index,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    RoutedExpertActivation activation,
    const std::optional<ttnn::Tensor>& dispatched_buffer_tail,
    uint32_t l1_budget,
    bool approx_activation) {
    // The kernels keep the gate / up results in an fp32 dest for the activation and accumulate the down projection in
    // fp32: only the math fidelity is the caller's.
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    if (compute_kernel_config.has_value()) {
        TT_FATAL(
            compute_kernel_config->fp32_dest_acc_en,
            "per_core_routed_expert_moe accumulates in an fp32 dest: fp32_dest_acc_en must be True");
        math_fidelity = compute_kernel_config->math_fidelity;
    }
    return ttnn::prim::per_core_routed_expert_moe(
        dispatched_buffer,
        gate_proj,
        up_proj,
        down_proj,
        expert_token_counts,
        global_expert_idx_table,
        expert_region_offsets,
        x_row_index,
        max_dispatched_tokens_per_expert,
        activation,
        math_fidelity,
        dispatched_buffer_tail,
        l1_budget,
        approx_activation);
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
