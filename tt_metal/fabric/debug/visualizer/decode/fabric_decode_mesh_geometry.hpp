// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Mesh geometry: what walking a packet's route needs beyond the model, built once per rank. Hops are placed by mesh
// coordinate: a router facing a direction on chip (y, x) reaches the chip one step that way, so every hop has a chip,
// on this rank or not. A hop's router is found by the side it receives from; the walk reads the rest of it, its link
// and its receivers, from the model.

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

#include <hostdevcommon/fabric_common.h>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::decode {

// A chip's place in its mesh: its row (y) and its column (x), as the manifest's mesh_coord gives them.
struct MeshCoord {
    uint32_t y = 0;
    uint32_t x = 0;

    bool operator==(const MeshCoord&) const = default;
};

// One mesh's grid: its shape, how it wraps, and the chip at each coordinate.
struct MeshGrid {
    MeshId mesh_id{0};
    uint32_t num_rows = 0;
    uint32_t num_columns = 0;
    // Which axes wrap: a step past the edge of a wrapping axis comes in at the other edge.
    manifest::MeshTorus torus;
    // The axis the express links run along. NONE when express routing is off.
    ExpressAxis express_axis = ExpressAxis::NONE;
    // Whether the corner chip, at (0, 0), has exactly two neighbors. In 1D the fabric then wires the two routers of
    // every chip with exactly two neighbors together, so a forward turns the corner
    // (FabricContext::is_wrap_around_mesh, FabricBuilder::get_router_connection_pairs).
    bool wraps_around = false;
    // The chip at each coordinate, row by row. Null where the manifest lists no chip.
    std::vector<std::optional<LogicalChipId>> chip_by_coord;
};

// The direction the router's kernel faces: its first ERISC's my_direction. Fails when the router's manifest entry has
// no ERISC fields.
eth_chan_directions find_router_facing(const manifest::Router& router);

// The direction opposite `direction`: north and south, east and west. Z is its own opposite: a Z link joins two Z
// routers.
eth_chan_directions get_opposite_direction(eth_chan_directions direction);

// The coordinate one step `direction` from `coord` in `mesh`: north is y - 1, south y + 1, east x + 1, west x - 1,
// wrapping on a torus axis. Null past an edge that doesn't wrap, along an axis of one chip, and for Z, which isn't a
// coordinate step.
std::optional<MeshCoord> step_mesh_coord(const MeshGrid& mesh, MeshCoord coord, eth_chan_directions direction);

// The geometry a packet's path is walked through: each mesh's coordinates, the step from one chip to the next, and
// which of this rank's routers receives what arrives on a side of a chip. Everything else about a router, a walk reads
// from the model. Built once per rank.
class MeshGeometry {
public:
    // Every mesh and chip the manifest lists, and the side every router on this rank receives from (its facing).
    // Fails on a mesh that isn't 2D, or a chip off its mesh or sharing a coordinate with another. No two routers of a
    // chip and routing plane face the same way: validate_manifest checks it.
    explicit MeshGeometry(const manifest::ManifestFacts& facts);

    // The mesh by its id, or null when the manifest has none.
    const MeshGrid* find_mesh(MeshId mesh_id) const;
    // Where a chip is in its mesh, or null when the manifest lists no such chip.
    std::optional<MeshCoord> find_chip_coord(FabricNodeId chip) const;
    // The chip at `coord` of mesh `mesh_id`, or null when there's none.
    std::optional<FabricNodeId> find_chip_at(MeshId mesh_id, MeshCoord coord) const;
    // The chip one coordinate step `direction` from `chip` (step_mesh_coord), or null when there's none.
    std::optional<FabricNodeId> find_next_chip(FabricNodeId chip, eth_chan_directions direction) const;
    // The cardinal directions from `chip` that reach a chip of its mesh, one bit per eth_chan_directions (as
    // Routing2DCodec's action bits are). Zero for a chip the manifest doesn't list.
    uint8_t find_neighbor_directions(FabricNodeId chip) const;

    // The router on `chip`, on routing plane `routing_plane`, that faces `facing`: the one whose receivers take what
    // arrives from that side. Null when it isn't on this rank.
    std::optional<manifest::RouterRef> find_receiving_router(
        FabricNodeId chip, routing_plane_id_t routing_plane, eth_chan_directions facing) const;

private:
    std::vector<MeshGrid> meshes_;
    std::map<FabricNodeId, MeshCoord> coord_by_chip_;
    std::map<std::tuple<FabricNodeId, routing_plane_id_t, eth_chan_directions>, manifest::RouterRef> router_by_side_;
};

}  // namespace tt::tt_fabric::decode
