// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "write_tensor_regions.hpp"

#include "ttnn/core.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/memory/buffer/shard_data_transfer.hpp>

namespace ttnn::experimental::region_write {

void write_tensor_regions(
    ttnn::Tensor& device_tensor,
    const std::vector<TensorRegionWrite>& writes,
    bool blocking,
    std::optional<QueueId> cq_id) {
    using namespace tt::tt_metal::distributed;
    TT_FATAL(is_device_tensor(device_tensor), "write_tensor_regions needs a device tensor");
    TT_FATAL(!device_tensor.is_sharded(), "write_tensor_regions supports interleaved buffers only");

    auto& mesh_buffer = const_cast<MeshBuffer&>(device_tensor.mesh_buffer());
    const MeshCoordinateRange mesh_range(device_tensor.device()->shape());
    const uint64_t page_size = mesh_buffer.page_size();
    std::vector<ShardDataTransfer> transfers;
    transfers.reserve(writes.size());
    for (const auto& w : writes) {
        TT_FATAL(mesh_range.contains(w.coord), "Coordinate {} is outside the mesh", w.coord);
        TT_FATAL(
            w.byte_offset % page_size == 0 && w.data.size() % page_size == 0,
            "Region [{}, {}) is not whole pages of {} bytes",
            w.byte_offset,
            w.byte_offset + w.data.size(),
            page_size);
        TT_FATAL(
            w.byte_offset + w.data.size() <= mesh_buffer.device_local_size(),
            "Region [{}, {}) exceeds the shard size {}",
            w.byte_offset,
            w.byte_offset + w.data.size(),
            mesh_buffer.device_local_size());
        transfers.push_back(ShardDataTransfer{w.coord}
                                .host_data(const_cast<std::byte*>(w.data.data()))
                                .region(tt::tt_metal::BufferRegion(w.byte_offset, w.data.size())));
    }
    // Non-owning: the tensor keeps the buffer alive for the call.
    std::shared_ptr<MeshBuffer> buffer(std::shared_ptr<MeshBuffer>{}, &mesh_buffer);
    ttnn::core::current_mesh_command_queue(*device_tensor.device(), cq_id)
        .enqueue_write_shards(buffer, transfers, blocking);
}

}  // namespace ttnn::experimental::region_write
