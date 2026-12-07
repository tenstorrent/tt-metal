// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include <tt-metalium/vocabulary/mesh_coord.hpp>

#include "impl/debug/inspector/types.hpp"

namespace tt::tt_metal {
class MeshTensor;
}  // namespace tt::tt_metal

namespace tt::tt_metal::inspector {

// `allocation_id` is used when the tensor's MeshBuffer owns no allocation, as for a view. `device_coords` are the
// devices of the mesh the tensor is on; empty means all of them.
TrackedTensorKey tracked_tensor_key(
    const MeshTensor& tensor,
    std::optional<uint64_t> allocation_id,
    std::span<const distributed::MeshCoordinate> device_coords);

// Records where the pages of `tensor` are on each of its devices local to this host; nullopt if there are none.
// Throws std::invalid_argument, with the reason, for a tensor that cannot be tracked.
std::optional<TrackedTensorData> build_tracked_tensor_data(
    const MeshTensor& tensor,
    std::string_view name,
    std::optional<uint64_t> allocation_id,
    std::span<const distributed::MeshCoordinate> device_coords);

}  // namespace tt::tt_metal::inspector
