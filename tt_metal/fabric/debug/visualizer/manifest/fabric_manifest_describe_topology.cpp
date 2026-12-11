// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The write-time describe functions for meshes and chips: describe_meshes down to describe_chip.

#include "tt_metal/fabric/control_plane.hpp"
#include <tt_stl/assert.hpp>

#include <algorithm>
#include <optional>
#include <utility>
#include <vector>

#include "tt_metal/fabric/builder/fabric_edge_capability.hpp"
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
    local.asic_id = control_plane.get_asic_id_from_fabric_node_id(node);
    chip.local = std::move(local);
    return chip;
}

Mesh describe_mesh(const FabricManifestContext& manifest_context, MeshId mesh_id) {
    const ControlPlane& control_plane = manifest_context.control_plane;
    // Get the mesh's shape and configuration
    const auto& mesh_graph = control_plane.get_mesh_graph();
    const MeshShape mesh_shape = mesh_graph.get_mesh_shape(mesh_id);
    Mesh mesh{
        .mesh_id = mesh_id,
        .torus = describe_mesh_torus(mesh_graph, mesh_id),
        .express_axis = express_axis_of(control_plane, mesh_id),
    };
    for (size_t dim = 0; dim < mesh_shape.dims(); ++dim) {
        mesh.shape.push_back(mesh_shape[dim]);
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
