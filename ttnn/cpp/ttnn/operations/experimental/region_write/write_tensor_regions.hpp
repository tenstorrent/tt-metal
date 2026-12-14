// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt_stl/span.hpp>

#include "ttnn/common/queue_id.hpp"

namespace ttnn {
class Tensor;
}  // namespace ttnn

namespace ttnn::experimental::region_write {

struct TensorRegionWrite {
    tt::tt_metal::distributed::MeshCoordinate coord;
    uint64_t byte_offset = 0;  // into that device's shard
    ttsl::Span<const std::byte> data;
    // Bytes from one page to the next in data; 0 means contiguous. Then data holds n pages, the last one ending it:
    // (n - 1) * src_page_stride + page size bytes.
    uint64_t src_page_stride = 0;
};

// Copies each write's pages, as they are, into one device's part of an interleaved mesh tensor, at byte_offset. Offset
// and size must be whole pages (one row of a ROW_MAJOR tensor); an empty write, or a write to another host's device,
// is skipped. The host buffers can be released when this returns. Fast dispatch copies the data into the command queue
// and, with blocking false, never waits for queued device work, unless one device's writes do not fit in its command
// queue's free space: then it waits until the device frees enough of it. Slow dispatch waits for the device to go idle
// and writes the data directly.
void write_tensor_regions(
    ttnn::Tensor& device_tensor,
    const std::vector<TensorRegionWrite>& writes,
    bool blocking = false,
    std::optional<QueueId> cq_id = std::nullopt);

}  // namespace ttnn::experimental::region_write
