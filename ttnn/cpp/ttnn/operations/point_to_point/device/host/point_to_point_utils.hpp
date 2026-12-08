// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#pragma once

// Helpers shared by the point_to_point source files. Not part of the op's installed API (see sources.cmake).

#include <cstdint>

#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::point_to_point {

namespace detail {

struct AlignedPacketDims {
    const uint32_t packet_size_bytes;
    const uint32_t max_num_pages_per_packet;
    const uint32_t num_page_segments;
    const uint32_t total_packets;
};

AlignedPacketDims compute_aligned_packet_dims(
    const DataType& dtype, uint32_t page_size_bytes, uint32_t num_pages, uint32_t alignment);

struct Fabric1DRoute {
    const uint32_t num_hops;
    const bool is_forward;
    const tt::tt_fabric::FabricNodeId neighbor_id;
};

Fabric1DRoute fabric_1d_routing(
    const MeshDevice* mesh_device,
    const MeshCoordinate& sender_coord,
    const MeshCoordinate& receiver_coord,
    ::ttnn::ccl::Topology topology);

// The fabric connection target for a peer: the peer itself on a 2D fabric; on a 1D fabric, the first direction, in
// the order N, S, E, W, Z, in which the peer is an immediate neighbour (the resolution legacy
// append_fabric_connection_rt_args used).
tt::tt_metal::experimental::FabricTargets fabric_target(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_fabric::FabricNodeId self,
    tt::tt_fabric::FabricNodeId peer);

}  // namespace detail

}  // namespace ttnn::operations::point_to_point
