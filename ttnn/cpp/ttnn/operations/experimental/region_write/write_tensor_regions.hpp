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

// Copies each write's bytes into one device's shard of an interleaved device tensor, at byte_offset. Offset and size
// must be whole pages (one row of a ROW_MAJOR tensor). The data is copied into the command queue before this returns,
// so the host buffers can be released right after.
void write_tensor_regions(
    ttnn::Tensor& device_tensor,
    const std::vector<TensorRegionWrite>& writes,
    bool blocking = false,
    std::optional<QueueId> cq_id = std::nullopt);

}  // namespace ttnn::experimental::region_write
