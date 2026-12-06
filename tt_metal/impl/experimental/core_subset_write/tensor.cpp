// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/core_subset_write/mesh_command_queue.hpp>
#include <tt-metalium/experimental/core_subset_write/tensor.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>

#include "tt_metal/impl/tensor/mesh_tensor_impl.hpp"
#include "tt_metal/impl/tensor/tensor_impl.hpp"

namespace tt::tt_metal::experimental::core_subset_write {

void enqueue_write_tensor(
    distributed::MeshCommandQueue& cq,
    const HostTensor& host_tensor,
    const MeshTensor& device_tensor,
    const CoreRangeSet& logical_core_filter) {
    TT_FATAL(
        is_uniform_write(host_tensor, device_tensor.device()),
        "core_subset_write::enqueue_write_tensor requires a uniform host->device transfer.");
    tensor_impl::validate_host_tensor_matches(host_tensor, device_tensor);

    // Pure data write into the device tensor's existing buffer; spec/topology of the device tensor
    // are intentionally not modified by a partial host->device copy.
    enqueue_write(
        cq, *device_tensor.impl().raw_mesh_buffer(), host_tensor.buffer(), /*blocking=*/false, logical_core_filter);
}

}  // namespace tt::tt_metal::experimental::core_subset_write
