// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <variant>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/operations/matmul_reduce_scatter/device/matmul_reduce_scatter_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// Fused row-parallel linear: every chip multiplies its K-slice (input_tensor (..., M, K) by weight (K, N)), the G chips
// of the group along cluster_axis sum their partials (fp32 adds, bf16 on the wire) and each keeps its 1/G block of rows
// (scatter_dim -2) or columns (scatter_dim -1). With split_width the output is returned as (lo, hi) along the last dim.
//
// overrides: the Python package's PLAN_OVERRIDES, read by the binding on every call. output_tensors: preallocated
// outputs in return order (empty: allocate). Refusals of the support contract throw
// operations::matmul_reduce_scatter::UnsupportedAxisValue; caller errors std::invalid_argument.
std::variant<Tensor, std::tuple<Tensor, Tensor>> matmul_reduce_scatter(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t scatter_dim = -2,
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear,
    std::optional<int32_t> num_links = std::nullopt,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<int32_t> split_width = std::nullopt,
    const std::optional<MemoryConfig>& split_memory_config = std::nullopt,
    const operations::matmul_reduce_scatter::PlanOverrides& overrides = {},
    const std::vector<std::optional<Tensor>>& output_tensors = {});

}  // namespace ttnn
