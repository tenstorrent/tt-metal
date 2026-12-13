// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_mm.hpp"

#include "device/aten_mm_device_operation.hpp"

namespace ttnn {

Tensor aten_mm(
    const Tensor& a,
    const Tensor& b,
    bool transpose_a,
    bool transpose_b,
    const std::optional<Tensor>& bias,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<std::string>& activation,
    const std::optional<Tensor>& residual) {
    using operations::aten_mm::AtenMmActivation;
    using operations::aten_mm::AtenMmParams;
    AtenMmActivation act = AtenMmActivation::NONE;
    if (activation.has_value()) {
        const std::string& name = *activation;
        if (name == "none") {
            act = AtenMmActivation::NONE;
        } else if (name == "gelu") {
            act = AtenMmActivation::GELU;
        } else if (name == "gelu_tanh") {
            act = AtenMmActivation::GELU_TANH;
        } else if (name == "silu") {
            act = AtenMmActivation::SILU;
        } else if (name == "relu") {
            act = AtenMmActivation::RELU;
        } else {
            TT_THROW("aten_mm: activation must be none, gelu, gelu_tanh, silu or relu, got {}", name);
        }
    }
    // default_compute_kernel_config(): HiFi4, exact math, fp32 DEST, half-sync DEST.
    const tt::tt_metal::ComputeConfigDescriptor config = compute_kernel_config.has_value()
                                                             ? *compute_kernel_config
                                                             : tt::tt_metal::ComputeConfigDescriptor{
                                                                   .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                                                                   .fp32_dest_acc_en = true,
                                                                   .dst_full_sync_en = false,
                                                                   .math_approx_mode = false,
                                                               };
    const AtenMmParams params{
        .transpose_a = transpose_a,
        .transpose_b = transpose_b,
        .math_fidelity = config.math_fidelity,
        .math_approx_mode = config.math_approx_mode,
        .dst_full_sync_en = config.dst_full_sync_en,
        .activation = act,
    };
    // The framework allocates the output before it validates: refuse here first, in the Python's order.
    operations::aten_mm::check_support(
        params, {.a = a, .b = b, .bias = bias, .output = output_tensor, .residual = residual}, config.fp32_dest_acc_en);
    return ttnn::prim::aten_mm(a, b, bias, output_tensor, params, residual);
}

}  // namespace ttnn
