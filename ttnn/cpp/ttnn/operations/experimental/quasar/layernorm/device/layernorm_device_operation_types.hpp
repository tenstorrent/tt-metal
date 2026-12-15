// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/common/thread_plan.hpp"
#include "ttnn/operations/normalization/layernorm/device/layernorm_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim::qsr {

// Attributes of the Quasar layer_norm / rms_norm. Mirrors ttnn::prim::LayerNormParams minus the distributed /
// fused-activation knobs, which this port does not carry.
struct LayerNormParams {
    float eps = 0.0f;
    tt::tt_metal::MemoryConfig output_mem_config;
    ttnn::prim::LayerNormProgramConfig program_config;  // shared with the original op
    DeviceComputeKernelConfig compute_kernel_config;
    std::optional<tt::tt_metal::DataType> dtype;
    ThreadPlan threads;
    ttnn::prim::LayerNormType norm_type = ttnn::prim::LayerNormType::LAYERNORM;  // RMSNORM: no mean subtraction
};

struct LayerNormInputs {
    Tensor input;
    std::optional<Tensor> residual_input_tensor;  // b
    std::optional<Tensor> weight;                 // gamma
    std::optional<Tensor> bias;                   // beta
    std::optional<Tensor> recip_tensor;           // ttnn.layer_norm's Welford reciprocal LUT; rejected here
};

}  // namespace ttnn::prim::qsr
