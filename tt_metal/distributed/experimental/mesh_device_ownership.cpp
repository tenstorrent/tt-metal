// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/mesh_device_ownership.hpp>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_metal::experimental {

distributed::multihost::Rank get_owner_rank(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& coord) {
    return distributed::multihost::Rank{mesh_device.impl().owner_rank(coord)};
}

}  // namespace tt::tt_metal::experimental
