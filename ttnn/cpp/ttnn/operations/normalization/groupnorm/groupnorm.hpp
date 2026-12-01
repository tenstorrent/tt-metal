// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// GroupNorm over an (N, 1, HW, C) channels-last activation.
//
//   input_tensor           bfloat16 / float32 / bfloat8_b, TILE or ROW_MAJOR; DRAM or L1 interleaved, or L1 block /
//                          height sharded
//   num_groups             >= 1, divides C
//   epsilon                > 0
//   weight, bias           optional (1, 1, 1, C), sharing dtype and layout
//   inplace                sharded input only: the result overwrites the input's shard and the input is returned
//   memory_config          interleaved input: None / DRAM interleaved (DRAM output) or L1 interleaved; sharded input:
//                          None or the input's own config
//   compute_kernel_config  accepted for caller compatibility and not used: the kernels need fp32 Dest accumulation
//                          and pick their own math fidelity
//   output_tensor          preallocated output matching the spec the op would allocate (not the input)
//
// Refusals: std::invalid_argument (ValueError) for structural errors; UnsupportedAxisValue / ExcludedCell /
// PlanNotImplemented (NotImplementedError) for inputs outside the support contract or with no plan that fits.
Tensor group_norm(
    const Tensor& input_tensor,
    int num_groups,
    float epsilon = 1e-12,
    const std::optional<Tensor>& weight = std::nullopt,
    const std::optional<Tensor>& bias = std::nullopt,
    bool inplace = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
