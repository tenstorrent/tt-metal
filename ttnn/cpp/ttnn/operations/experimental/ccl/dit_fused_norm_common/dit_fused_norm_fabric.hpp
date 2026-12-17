// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt_stl/assert.hpp>

namespace ttnn::experimental::ccl {

// The fabric connection target of the dit fused norm forwarder toward a ring neighbour: the neighbour itself on a 2D
// fabric; on a 1D fabric, the first direction, in the order N, S, E, W, Z, in which it is an immediate neighbour (the
// resolution legacy append_fabric_connection_rt_args used).
inline tt::tt_metal::experimental::FabricTargets dit_fused_norm_fabric_target(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_fabric::FabricNodeId self,
    tt::tt_fabric::FabricNodeId neighbor) {
    using tt::tt_fabric::RoutingDirection;
    if (tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(mesh_device))) {
        return tt::tt_metal::experimental::Fabric2DTargets{neighbor};
    }
    for (const auto direction :
         {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W, RoutingDirection::Z}) {
        const auto neighbours = tt::tt_fabric::pipeline_get_chip_neighbors(mesh_device, self, direction);
        const auto it = neighbours.find(*neighbor.mesh_id);
        if (it != neighbours.end() && std::ranges::find(it->second, neighbor.chip_id) != it->second.end()) {
            return tt::tt_metal::experimental::Fabric1DTargets{direction};
        }
    }
    TT_THROW("Could not find any forwarding direction from {} to {}", self, neighbor);
}

}  // namespace ttnn::experimental::ccl
