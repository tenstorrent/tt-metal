// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "layernorm_types.hpp"
#include <tt-metalium/experimental/llk2_switch.hpp>

namespace ttnn::prim {

struct LayerNormParams {
    LayerNormType norm_type = LayerNormType::LAYERNORM;
    DistributedLayerNormStage distributed_norm_stage = DistributedLayerNormStage::NOT_DISTRIBUTED;
    float eps = 0.0f;
    MemoryConfig output_mem_config;
    LayerNormProgramConfig program_config;
    DeviceComputeKernelConfig compute_kernel_config;
    std::optional<DataType> dtype;
    std::optional<operations::unary::UnaryWithParam> fused_activation;
    // LLK 2.0 switch, read at launch (Switch::at_launch), so it is in the program-cache key (hashed with the other
    // attributes). With it on, the factory selects the 2.0 compute kernel for the traced variants it supports
    // (layernorm_op_multi_core.cpp).
    tt::tt_metal::experimental::llk2::Switch llk2{};
};

struct LayerNormInputs {
    Tensor input;
    std::optional<Tensor> residual_input_tensor;  // b
    std::optional<Tensor> weight;                 // gamma
    std::optional<Tensor> bias;                   // beta
    std::optional<Tensor> stats;                  // for POST_ALL_GATHER
    std::optional<Tensor> recip_tensor;           // reciprocal LUT for welford algorithm
};

}  // namespace ttnn::prim
