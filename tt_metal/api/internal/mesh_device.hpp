// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Upstream tt-metal moved MeshDevice::get_device into these free functions. This fork still has the member
// functions, so these forward to them; ops ported from upstream (deepseek_prefill dispatch_fabric2d /
// combine_fabric2d) compile unchanged.

#include <tt-metalium/device_types.hpp>
#include <tt-metalium/mesh_coord.hpp>
#include <tt-metalium/mesh_device.hpp>

namespace tt::tt_metal::internal {

inline IDevice* get_device(const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& coord) {
    return mesh_device.get_device(coord);
}

inline IDevice* get_device(const distributed::MeshDevice& mesh_device, ChipId physical_device_id) {
    return mesh_device.get_device(physical_device_id);
}

}  // namespace tt::tt_metal::internal
