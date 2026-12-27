// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/minimal_matmul/device/minimal_matmul_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttml::metal::ops::minimal_matmul_row_reduce_scatter_async {
using ttnn::experimental::prim::MinimalMatmulConfig;

inline constexpr uint32_t kDefaultBlockTiles = 8;

struct MinimalMatmulRowReduceScatterAsyncParams {
    std::optional<MinimalMatmulConfig> config;
    std::optional<tt::tt_metal::MemoryConfig> output_mem_config;
    std::optional<tt::tt_metal::DataType> output_dtype;
    ttnn::DeviceComputeKernelConfig compute_kernel_config;
    uint32_t ring_size = 1;
    std::optional<uint32_t> cluster_axis;
    uint32_t num_links = 1;
    uint32_t num_directions = 2;  // 2: the N blocks alternate between the two ways round the ring; 1: all go forward
    std::vector<ttnn::GlobalSemaphore> semaphores;  // one per ring direction
    bool transpose_a = false;
    bool transpose_b = false;
    // With it the senders start behind a barrier.
    std::optional<ttnn::GlobalSemaphore> barrier_semaphore;
};

struct MinimalMatmulRowReduceScatterAsyncInputs {
    ttnn::Tensor input_tensor;
    ttnn::Tensor weight_tensor;
    ttnn::Tensor persistent_buffer;
};
}  // namespace ttml::metal::ops::minimal_matmul_row_reduce_scatter_async
