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
//   memory_config          interleaved input: None / DRAM interleaved (DRAM output) or L1 interleaved; sharded input:
//                          None or the input's own config
//   inplace                true: sharded input only, the result overwrites the input's shard and the input is
//                          returned. nullopt: in place for a sharded input when no output_tensor is given and
//                          output_layout (if set) keeps the input's layout, out of place otherwise
//   compute_kernel_config  accepted and not used: the kernels need fp32 Dest accumulation and pick their own math
//                          fidelity; warns once per process
//   output_tensor          preallocated output matching the spec the op would allocate (not the input)
//
// The parameter positions are the native op's, so positional C++ callers written against it keep their meaning.
// Deprecated (warn once per process each, removal tracked by TODO(#<removal issue>)):
//   input_mask, negative_mask, core_grid, num_out_blocks, use_welford  ignored
//   dtype                  must equal the input's dtype, as on the native op (the output always has it)
//   output_layout          applied to the result with ttnn::to_layout when it differs from the op's own layout
//
// Refusals: std::invalid_argument (ValueError) for structural errors; UnsupportedAxisValue / ExcludedCell /
// PlanNotImplemented (NotImplementedError) for inputs outside the support contract or with no plan that fits.
Tensor group_norm(
    const Tensor& input_tensor,
    int num_groups,
    float epsilon = 1e-12,
    const std::optional<Tensor>& input_mask = std::nullopt,
    const std::optional<Tensor>& weight = std::nullopt,
    const std::optional<Tensor>& bias = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<DataType> dtype = std::nullopt,
    std::optional<CoreGrid> core_grid = std::nullopt,
    std::optional<bool> inplace = std::nullopt,
    std::optional<Layout> output_layout = std::nullopt,
    std::optional<int> num_out_blocks = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    const std::optional<Tensor>& negative_mask = std::nullopt,
    bool use_welford = false,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
