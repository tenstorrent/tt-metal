// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "device/minimal_matmul_row_reduce_scatter_async_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttml::metal {
// A matmul whose product is reduce-scattered over the ring on cluster_axis while the matmul runs: every device
// multiplies its own input by its own weight, the ring sums the products and each device keeps its stripe of the
// summed rows, so the output is [M / ring_size, N] and device i of the ring holds stripe i.
//
// The first operand is stored [M, K], or [K, M] with transpose_a; the second [K, N], or [N, K] with transpose_b.
// num_links: fabric links per direction (by default every link of the axis the matmul grid has room for.)
//
// persistent_buffer is workspace for the whole [M, N] product in bf16: the running sums a neighbour sends land in it
// and the device's own can wait in it for their sender. A neighbour writes into it from the start of a call and can
// be one call ahead, so alternate two buffers between back-to-back calls on the same ring.
//
// multi_device_global_semaphore holds two distinct semaphores, one per ring direction, on the whole compute grid,
// starting at 0 and used by this op only. One pair serves back-to-back calls of any shape that have the same
// cluster_axis, num_links and matmul grid. Calls on another cluster_axis take a pair and two buffers of their own,
// alternated over that axis's calls. Calls with another num_links or matmul grid take a pair of their own.
ttnn::Tensor minimal_matmul_row_reduce_scatter_async(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    const ttnn::Tensor& persistent_buffer,
    const std::vector<tt::tt_metal::GlobalSemaphore>& multi_device_global_semaphore,
    std::optional<uint32_t> cluster_axis = std::nullopt,
    std::optional<uint32_t> num_links = std::nullopt,
    const std::optional<const ttnn::experimental::prim::MinimalMatmulConfig>& config = std::nullopt,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    std::optional<const ttnn::DataType> dtype = std::nullopt,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    bool transpose_a = false,
    bool transpose_b = false,
    bool bidirectional = true);
}  // namespace ttml::metal
