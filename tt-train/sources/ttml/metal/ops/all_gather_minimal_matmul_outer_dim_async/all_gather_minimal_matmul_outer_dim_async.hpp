// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "device/all_gather_minimal_matmul_outer_dim_async_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttml::metal {
// A matmul with one operand, gathered_tensor, sharded along its outer dimension (one stripe per device on
// cluster_axis) and gathered over fabric while the matmul runs:
//   gather_in0 = false: input @ gathered. The gathered tensor is the second operand, sharded along its outer
//                       dimension (columns / N).
//   gather_in0 = true: gathered @ input. The gathered tensor is the first operand [M, K], sharded along its outer
//                      dimension (rows / M).
//
// The second operand is stored [N, K] with transpose_b, else [K, N].
//
// persistent_gather_buffer is workspace the size of the whole gathered tensor for the remote stripes; the local stripe
// is read straight from gathered_tensor and copied into it only with copy_local_stripe. Neighbours write into it from
// the start of a call and can be one call ahead, so without barrier_semaphore: allocate two buffers once and keep
// them, alternate them between back-to-back calls on the same ring, and don't fill, free or reuse them in between.
//
// barrier_semaphore makes a sender wait until the device it writes to has entered the call, so the buffer can be
// allocated for the call and freed after it. It is one more semaphore, kept by the same rules as the others, and
// never one that another op or a call on another cluster_axis uses.
//
// copy_local_stripe (gather_in0 only) copies the local stripe into persistent_gather_buffer as well, so the buffer
// holds the whole gathered tensor once the call is done.
//
// multi_device_global_semaphore holds one semaphore per ring device, all distinct, starting at 0 and used by this op
// only. They are never reset: each call takes back only its own counts. One set serves calls of any shape, but not
// calls that differ in num_links, topology, cluster_axis or grid, unless the device is synchronized in between.
ttnn::Tensor all_gather_minimal_matmul_outer_dim_async(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& gathered_tensor,
    const ttnn::Tensor& persistent_gather_buffer,
    const std::vector<tt::tt_metal::GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t cluster_axis,
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Ring,
    const std::optional<const ttnn::experimental::prim::MinimalMatmulConfig>& config = std::nullopt,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    std::optional<const ttnn::DataType> dtype = std::nullopt,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    uint32_t num_links = 1,
    bool transpose_b = true,
    bool gather_in0 = false,
    bool copy_local_stripe = false,
    const std::optional<tt::tt_metal::GlobalSemaphore>& barrier_semaphore = std::nullopt);
}  // namespace ttml::metal
