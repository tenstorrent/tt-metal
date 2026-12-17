// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "routed_expert_rms_norm.hpp"

#include "device/routed_expert_rms_norm_device_operation.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm {

ttnn::Tensor routed_expert_rms_norm(
    const ttnn::Tensor& y,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const std::vector<ttnn::Tensor>& gammas,
    float epsilon,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config) {
    // HiFi4 with fp32 DEST by default.
    const auto kernel_config = init_device_compute_kernel_config(
        y.device()->arch(),
        compute_kernel_config,
        tt::tt_metal::MathFidelity::HiFi4,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true);
    return ttnn::prim::routed_expert_rms_norm(
        y, expert_region_offsets, expert_token_counts, global_expert_idx_table, gammas, epsilon, kernel_config);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_rms_norm
