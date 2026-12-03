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
};

// Copies each write's bytes, as they are, into one device's part of an interleaved mesh tensor, at byte_offset. Offset
// and size must be whole pages (one row of ROW_MAJOR, one tile of TILE); an empty write, or a write to another host's
// device, is skipped. The data is copied into the command
// queue before this returns, so the host buffers can be released right after. It never waits for queued device work,
// unless one device's writes do not fit in its command queue's free space: then it waits until the device frees enough
// of it.
void write_tensor_regions(
    ttnn::Tensor& device_tensor,
    const std::vector<TensorRegionWrite>& writes,
    bool blocking = false,
    std::optional<QueueId> cq_id = std::nullopt);

}  // namespace ttnn::experimental::region_write
