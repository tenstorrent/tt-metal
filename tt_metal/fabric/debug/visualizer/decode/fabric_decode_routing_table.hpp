// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// routing_l1_info_t decoded into typed structs: every member of the chip's routing table except state_manager, which is
// the router's own. Each member is read through the kernel's own readers and named through the kernel's own types.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <hostdevcommon/fabric_common.h>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"

namespace tt::tt_fabric::decode {

// A 2-bit action-vector or multicast-tree code on an axis: STOP or a direction.
enum class AxisCode2d : uint8_t {
    STOP,
    EAST,
    WEST,
    NORTH,
    SOUTH,
    Z,
};

using DirectionTableEntry = std::variant<eth_chan_directions, eth_chan_magic_values>;

struct ChipRoutingIdentity {
    uint16_t mesh_id = 0;
    uint16_t device_id = 0;
    std::array<uint8_t, 2> mesh_coord{};
    std::array<uint8_t, 2> mesh_shape{};
};

struct McastTreeEdge {
    uint32_t child = 0;
    uint32_t parent = 0;
    AxisCode2d direction = AxisCode2d::STOP;
};

struct McastTrees2d {
    std::vector<McastTreeEdge> y;
    std::vector<McastTreeEdge> x;
};

struct ActionVectors2d {
    std::vector<std::vector<AxisCode2d>> y;
    std::vector<std::vector<AxisCode2d>> x;
};

struct PathTable1dEntry {
    uint32_t index = 0;
    size_t hops = 0;
    std::vector<RoutingFieldsConstants::LowLatency::HopAction> actions;
};

struct PathTable1d {
    std::vector<PathTable1dEntry> entries;
    uint32_t num_zero_entries = 0;
};

struct RoutingTable1d {
    // Null when the manifest has no 1D stride.
    std::optional<PathTable1d> path_table;
};

struct RoutingTable2d {
    std::map<std::string, uint8_t> exit_nodes;
    // Null when the table's shape can't be a 2D one.
    std::optional<ActionVectors2d> action_vectors;
    std::optional<McastTrees2d> multicast_trees;
};

using RoutingTableMode = std::variant<RoutingTable1d, RoutingTable2d>;

// Every member of a chip's routing_l1_info_t except state_manager (which belongs to each router).
struct ChipRoutingTable {
    ChipRoutingIdentity identity;
    std::vector<std::optional<DirectionTableEntry>> intra_mesh_directions;
    std::map<std::string, std::optional<DirectionTableEntry>> inter_mesh_directions;
    RoutingTableMode mode;
};

ChipRoutingTable decode_chip_routing_table(const routing_l1_info_t& table, const ValueContext& context);

}  // namespace tt::tt_fabric::decode
