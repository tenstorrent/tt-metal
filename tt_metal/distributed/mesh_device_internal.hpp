// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/vocabulary/device_types.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal {
class Device;
}  // namespace tt::tt_metal

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

// Lightweight chip accessors for runtime code that should not pull in mesh_device_impl.hpp.
// Defined in mesh_device.cpp.
namespace tt::tt_metal::internal {

// Returns the chip at `coord`, or nullptr if `coord` is outside the mesh. Throws if the device is remote.
Device* get_device(const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& coord);

// Returns the chip with physical id `physical_device_id`. Throws if it is not in the mesh or is remote.
Device* get_device(const distributed::MeshDevice& mesh_device, ChipId physical_device_id);

}  // namespace tt::tt_metal::internal
