// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "write_tensor_regions.hpp"

#include "ttnn/core.hpp"
#include "ttnn/graph/graph_serialization.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

#include <algorithm>
#include <cstdlib>

#include <internal/graph_function_abort.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/experimental/shard_data_transfer.hpp>
#include <tt-metalium/memory/buffer/shard_data_transfer.hpp>

namespace ttnn::experimental::region_write {

void write_tensor_regions(
    ttnn::Tensor& device_tensor,
    const std::vector<TensorRegionWrite>& writes,
    bool blocking,
    std::optional<QueueId> cq_id) {
    using namespace tt::tt_metal::distributed;
    tt::tt_metal::internal::ScopedTrackedFunction tracked(
        "ttnn::experimental::region_write::write_tensor_regions", device_tensor, blocking, cq_id);
    TT_FATAL(is_device_tensor(device_tensor), "write_tensor_regions needs a device tensor");
    TT_FATAL(!device_tensor.is_sharded(), "write_tensor_regions supports interleaved buffers only");
    // Slow dispatch offsets the source pointer by the region again; each write's data starts at its region.
    TT_FATAL(std::getenv("TT_METAL_SLOW_DISPATCH_MODE") == nullptr, "write_tensor_regions needs fast dispatch");

    auto& mesh_buffer = const_cast<MeshBuffer&>(device_tensor.mesh_buffer());
    const auto coords = device_tensor.device_storage().get_coords();
    const uint64_t page_size = mesh_buffer.page_size();
    const uint64_t shard_size = mesh_buffer.device_local_size();
    std::vector<ShardDataTransfer> transfers;
    transfers.reserve(writes.size());
    for (const auto& w : writes) {
        TT_FATAL(
            std::ranges::find(coords, w.coord) != coords.end(),
            "Coordinate {} is not a device of this tensor",
            w.coord);
        uint64_t size = w.data.size();
        if (w.src_page_stride != 0 && size != 0) {
            TT_FATAL(
                w.src_page_stride >= page_size && size >= page_size && (size - page_size) % w.src_page_stride == 0,
                "{} bytes at a stride of {} are not whole pages of {} bytes",
                size,
                w.src_page_stride,
                page_size);
            size = ((size - page_size) / w.src_page_stride + 1) * page_size;
        }
        TT_FATAL(
            w.byte_offset % page_size == 0 && size % page_size == 0,
            "Region [{}, {}) is not whole pages of {} bytes",
            w.byte_offset,
            w.byte_offset + size,
            page_size);
        TT_FATAL(
            w.byte_offset <= shard_size && size <= shard_size - w.byte_offset,
            "Region of {} bytes at {} exceeds the shard size {}",
            size,
            w.byte_offset,
            shard_size);
        if (size == 0) {
            continue;
        }
        auto& transfer = transfers.emplace_back(w.coord);
        transfer.host_data(const_cast<std::byte*>(w.data.data()))
            .region(tt::tt_metal::BufferRegion(w.byte_offset, size));
        tt::tt_metal::experimental::ShardDataTransferSetHostPageStride(transfer, w.src_page_stride);
    }
    // Non-owning: the tensor keeps the buffer alive for the call.
    std::shared_ptr<MeshBuffer> buffer(std::shared_ptr<MeshBuffer>{}, &mesh_buffer);
    if (!transfers.empty()) {
        ttnn::core::current_mesh_command_queue(*device_tensor.device(), cq_id)
            .enqueue_write_shards(buffer, transfers, blocking);
    }
    device_tensor = ttnn::set_tensor_id(device_tensor);
    tracked.end(device_tensor);
}

}  // namespace ttnn::experimental::region_write
