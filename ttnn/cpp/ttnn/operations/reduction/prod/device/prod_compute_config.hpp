// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

// Same default as the generic reductions: fp32 DEST, with HiFi3 on Wormhole where HiFi4 and fp32 DEST
// do not mix.
inline DeviceComputeKernelConfig prod_compute_kernel_config(
    tt::ARCH arch, const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    ttnn::verify_numerical_configuration(arch, compute_kernel_config);
    return ttnn::init_device_compute_kernel_config(
        arch,
        compute_kernel_config,
        arch == tt::ARCH::WORMHOLE_B0 ? tt::tt_metal::MathFidelity::HiFi3 : tt::tt_metal::MathFidelity::HiFi4,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true);
}

inline void validate_prod_numerics(
    const Tensor& input, const DeviceComputeKernelConfig& compute_kernel_config, bool fast_and_approximate_mode) {
    TT_FATAL(
        input.dtype() != tt::tt_metal::DataType::FLOAT32 || fast_and_approximate_mode ||
            compute_kernel_config.fp32_dest_acc_en,
        "ttnn.prod on FLOAT32 input needs fp32_dest_acc_en=True, or fast_and_approximate_mode=True for the FPU path");
    // Quasar cannot pack a 16-bit DEST to FLOAT32, and its 16-bit DEST SFPU multiply truncates every factor.
    TT_FATAL(
        input.device()->arch() != tt::ARCH::QUASAR || compute_kernel_config.fp32_dest_acc_en ||
            (input.dtype() != tt::tt_metal::DataType::FLOAT32 && fast_and_approximate_mode),
        "ttnn.prod on Quasar needs fp32_dest_acc_en=True, except for non-FLOAT32 input with "
        "fast_and_approximate_mode=True");
}

}  // namespace ttnn::prim
