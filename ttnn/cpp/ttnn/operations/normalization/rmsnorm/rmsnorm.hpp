// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/normalization/layernorm/device/layernorm_types.hpp"

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// The rms_norm default compute config: layer_norm's default, math_approx_mode=false and fp32_dest_acc_en=true with
// HiFi3 on Wormhole and HiFi4 elsewhere.
// rms_norm uses bf16 accumulation in two cases: with a ROW_MAJOR weight or bias, and with subblock_w > 4.
DeviceComputeKernelConfig rmsnorm_default_compute_config(tt::ARCH arch);

Tensor rms_norm(
    const Tensor& input_tensor,
    float epsilon = 1e-12,
    const std::optional<const Tensor>& weight = std::nullopt,
    const std::optional<const Tensor>& bias = std::nullopt,
    const std::optional<const Tensor>& residual_input_tensor = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<const prim::LayerNormProgramConfig>& program_config = std::nullopt,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    const std::optional<DataType>& dtype = std::nullopt);

}  // namespace ttnn
