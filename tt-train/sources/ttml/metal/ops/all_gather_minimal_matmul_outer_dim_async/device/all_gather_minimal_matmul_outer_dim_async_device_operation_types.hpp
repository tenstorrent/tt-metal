// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/minimal_matmul/device/minimal_matmul_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttml::metal::ops::all_gather_minimal_matmul_outer_dim_async {

using ttnn::experimental::prim::MinimalMatmulConfig;

inline constexpr uint32_t kDefaultBlockTiles = 8;

struct AllGatherMinimalMatmulOuterDimAsyncParams {
    std::optional<MinimalMatmulConfig> config;
    std::optional<tt::tt_metal::MemoryConfig> output_mem_config;
    std::optional<tt::tt_metal::DataType> output_dtype;
    ttnn::DeviceComputeKernelConfig compute_kernel_config;
    uint32_t ring_size = 1;
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Ring;
    std::optional<uint32_t> cluster_axis;
    uint32_t num_links = 1;
    std::vector<ttnn::GlobalSemaphore> semaphores;
    bool transpose_b = true;
    bool gather_in0 = false;  // the gathered tensor is the matmul's first operand (in0), otherwise it's in1
    // The gather buffer gets the device's own stripe too.
    bool copy_local_stripe = false;
    // With it the senders start behind a barrier.
    std::optional<ttnn::GlobalSemaphore> barrier_semaphore;
};

struct AllGatherMinimalMatmulOuterDimAsyncInputs {
    ttnn::Tensor input_tensor;
    ttnn::Tensor gathered_tensor;
    ttnn::Tensor persistent_gather_buffer;
};
}  // namespace ttml::metal::ops::all_gather_minimal_matmul_outer_dim_async
