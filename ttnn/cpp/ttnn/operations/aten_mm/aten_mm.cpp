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
    const std::optional<Tensor>& output_tensor) {
    using operations::aten_mm::AtenMmParams;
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
    };
    // The framework allocates the output before it validates: refuse here first, in the Python's order.
    operations::aten_mm::check_support(
        params, {.a = a, .b = b, .bias = bias, .output = output_tensor}, config.fp32_dest_acc_en);
    return ttnn::prim::aten_mm(a, b, bias, output_tensor, params);
}

}  // namespace ttnn
