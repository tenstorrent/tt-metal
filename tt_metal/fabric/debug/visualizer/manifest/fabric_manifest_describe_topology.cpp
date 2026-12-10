// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The write-time describe functions for meshes and chips: describe_meshes down to describe_chip.

#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <tt_stl/assert.hpp>

#include <algorithm>
#include <array>
#include <optional>
#include <utility>
#include <vector>

#include "tt_metal/fabric/axis_route_topology.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_describe.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_describe_chip.hpp"

namespace tt::tt_fabric::manifest {

namespace {

Chip describe_chip(const FabricManifestContext& manifest_context, FabricNodeId node) {
    const ControlPlane& control_plane = manifest_context.control_plane;
    // Get the chip's coordinates in its mesh
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const MeshCoordinate mesh_coord = mesh_graph.chip_to_coordinate(node.mesh_id, node.chip_id);
    std::vector<uint32_t> coords(mesh_coord.coords().begin(), mesh_coord.coords().end());
    std::optional<uint32_t> host_rank;
    if (const auto owner = mesh_graph.get_host_rank_for_chip(node.mesh_id, node.chip_id); owner.has_value()) {
        host_rank = **owner;
    }

    Chip chip{.chip_id = node.chip_id, .mesh_coord = std::move(coords), .host_rank = host_rank};

    // Non-local chips, where locality is at the host rank granularity, can only be described by their place in the
    // mesh. The chip's owning rank takes care of more in depth description.
    const auto physical_chip_id = control_plane.try_get_physical_chip_id_from_fabric_node_id(node);
    if (!physical_chip_id.has_value()) {
        return chip;
    }

    // A chip that built no routers published nothing, so it starts with no routers
    const auto& published_chips = manifest_context.builder_context.get_manifest_chips();
    LocalChip local = published_chips.has(*physical_chip_id) ? published_chips.get(*physical_chip_id) : LocalChip{};

    // Fill in the chip's ids
    local.physical_chip_id = *physical_chip_id;
    local.asic_id = HexU64{*control_plane.get_asic_id_from_fabric_node_id(node)};
    chip.local = std::move(local);
    return chip;
}

// The axis `mesh_id`'s express links run along, or null for a mesh without express routing.
std::optional<Fabric2DAxis> describe_express_axis(const ControlPlane& control_plane, MeshId mesh_id) {
    if (!control_plane.express_routing_enabled(mesh_id)) {
        return std::nullopt;
    }
    const AxisRouteTopology* express_rings = control_plane.ring_for_direction(mesh_id, RoutingDirection::Z);
    return static_cast<Fabric2DAxis>(express_rings->axis_dim);
}

// Describes how each VC's credits travel on a mesh on this host. VCs no router has senders on are left out.
std::vector<VcCreditTransport> describe_credit_transport(
    const FabricManifestContext& manifest_context, MeshId mesh_id) {
    const FabricBuilderContext& builder_context = manifest_context.builder_context;
    const auto& plan = builder_context.get_stream_assignment(mesh_id).plan();
    static_assert(builder_config::MAX_NUM_VCS == 3, "CreditTransportPlan has one bool per VC");
    const std::array<bool, builder_config::MAX_NUM_VCS> vc_uses_counters = {
        plan.vc0_uses_counters, plan.vc1_uses_counters, plan.vc2_uses_counters};
    std::vector<VcCreditTransport> transport;
    for (uint32_t vc = 0; vc < builder_config::MAX_NUM_VCS; ++vc) {
        if (builder_context.get_max_sender_channels_per_vc()[vc] == 0) {
            continue;
        }
        transport.push_back(VcCreditTransport{
            .vc = vc,
            .backing = vc_uses_counters[vc] ? CreditBacking::L1_COUNTER : CreditBacking::STREAM_REGISTER,
        });
    }
    return transport;
}

Mesh describe_mesh(const FabricManifestContext& manifest_context, MeshId mesh_id) {
    const ControlPlane& control_plane = manifest_context.control_plane;
    // Get the mesh's shape and configuration
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const MeshShape mesh_shape = mesh_graph.get_mesh_shape(mesh_id);
    Mesh mesh{.mesh_id = mesh_id, .express_routing = control_plane.express_routing_enabled(mesh_id)};
    for (size_t dim = 0; dim < mesh_shape.dims(); ++dim) {
        mesh.shape.push_back(mesh_shape[dim]);
    }

    mesh.torus = describe_mesh_torus(mesh_graph, mesh_id);
    mesh.express_axis = describe_express_axis(control_plane, mesh_id);

    // The builder context plans credits only for the meshes on this host
    const auto local_mesh_ids = control_plane.get_local_mesh_id_bindings();
    if (std::ranges::find(local_mesh_ids, mesh_id) != local_mesh_ids.end()) {
        mesh.credit_transport = describe_credit_transport(manifest_context, mesh_id);
    }

    // Describe each chip in the mesh
    for (const auto& [_, fabric_chip_id] : mesh_graph.get_chip_ids(mesh_id)) {
        mesh.chips.push_back(describe_chip(manifest_context, FabricNodeId(mesh_id, fabric_chip_id)));
    }

    return mesh;
}

}  // namespace

MeshTorus describe_mesh_torus(const MeshGraph& mesh_graph, MeshId mesh_id) {
    const MeshShape mesh_shape = mesh_graph.get_mesh_shape(mesh_id);

    // Chip 0 is the top-left corner of the mesh. Without a wrap it has only E and S neighbors. Wrapping adds an edge
    // to the far end of its row (W edge, columns wrap, x) and to the far end of its column (N edge, rows wrap, y).
    //
    //   columns wrap (x): chip 0 reaches      rows wrap (y): chip 0 reaches
    //   chip 2 by going west                  chip 6 by going north
    //
    //   +-------------------------+           +--[ 0 ]--[ 1 ]--[ 2 ]
    //   |                         |           |    |      |      |
    //   +--[ 0 ]--[ 1 ]--[ 2 ]----+           |  [ 3 ]--[ 4 ]--[ 5 ]
    //        |      |      |                  |    |      |      |
    //      [ 3 ]--[ 4 ]--[ 5 ]                +--[ 6 ]--[ 7 ]--[ 8 ]
    //        |      |      |
    //      [ 6 ]--[ 7 ]--[ 8 ]
    //
    //   no wrap: E, S    columns wrap: E, S, W    rows wrap: E, S, N    both: E, S, W, N
    const auto& top_left_corner_chip_edges = mesh_graph.get_intra_mesh_connectivity().at(*mesh_id).at(0);
    // Check if any of the corner chip's edges have connections to the wrapping direction
    const auto has_edge_toward = [&](RoutingDirection direction) {
        return std::ranges::any_of(
            top_left_corner_chip_edges, [&](const auto& edge) { return edge.second.port_direction == direction; });
    };
    return MeshTorus{.y = has_edge_toward(RoutingDirection::N), .x = has_edge_toward(RoutingDirection::W)};
}

std::vector<Mesh> describe_meshes(const FabricManifestContext& manifest_context) {
    auto mesh_ids = manifest_context.control_plane.get_mesh_graph().get_all_mesh_ids();
    std::ranges::sort(mesh_ids, {}, [](const MeshId& mesh_id) { return *mesh_id; });
    std::vector<Mesh> meshes;
    meshes.reserve(mesh_ids.size());
    for (const auto& mesh_id : mesh_ids) {
        meshes.push_back(describe_mesh(manifest_context, mesh_id));
    }
    return meshes;
}

}  // namespace tt::tt_fabric::manifest
