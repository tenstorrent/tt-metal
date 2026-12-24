// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_minimal_matmul_outer_dim_async.hpp"

#include "device/all_gather_minimal_matmul_outer_dim_async_device_operation.hpp"

namespace ttml::metal {
ttnn::Tensor all_gather_minimal_matmul_outer_dim_async(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& gathered_tensor,
    const ttnn::Tensor& persistent_gather_buffer,
    const std::vector<tt::tt_metal::GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t cluster_axis,
    ttnn::ccl::Topology topology,
    const std::optional<const ttnn::experimental::prim::MinimalMatmulConfig>& config,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    std::optional<const ttnn::DataType> dtype,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config,
    uint32_t num_links,
    bool transpose_b,
    bool gather_in0,
    bool copy_local_stripe,
    const std::optional<tt::tt_metal::GlobalSemaphore>& barrier_semaphore) {
    return ttnn::prim::ttml_all_gather_minimal_matmul_outer_dim_async(
        input_tensor,
        gathered_tensor,
        persistent_gather_buffer,
        multi_device_global_semaphore,
        cluster_axis,
        topology,
        config,
        memory_config,
        dtype,
        compute_kernel_config,
        num_links,
        transpose_b,
        gather_in0,
        copy_local_stripe,
        barrier_semaphore);
}
}  // namespace ttml::metal
