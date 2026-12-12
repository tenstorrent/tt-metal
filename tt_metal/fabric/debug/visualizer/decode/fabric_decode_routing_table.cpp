// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing_table.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <functional>
#include <numeric>
#include <optional>
#include <string>

#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/routing_2d_table_builder.hpp"

namespace tt::tt_fabric::decode {

namespace {

std::optional<DirectionTableEntry> decode_direction_table_entry(uint8_t original_direction) {
    if (original_direction < eth_chan_directions::COUNT) {
        return static_cast<eth_chan_directions>(original_direction);
    }
    const auto magic = static_cast<eth_chan_magic_values>(original_direction);
    if (find_enum_name(magic).has_value()) {
        return magic;
    }
    return std::nullopt;
}

AxisCode2d decode_2d_axis_code(Fabric2DAxis axis, uint8_t code) {
    const uint8_t action = Routing2DCodec::widen(axis, code);
    if (action == 0) {
        return AxisCode2d::STOP;
    }
    switch (static_cast<eth_chan_directions>(std::countr_zero(action))) {
        case eth_chan_directions::EAST: return AxisCode2d::EAST;
        case eth_chan_directions::WEST: return AxisCode2d::WEST;
        case eth_chan_directions::NORTH: return AxisCode2d::NORTH;
        case eth_chan_directions::SOUTH: return AxisCode2d::SOUTH;
        case eth_chan_directions::Z: return AxisCode2d::Z;
        case eth_chan_directions::COUNT: break;
    }
    TT_FATAL(
        false,
        "DRIFT CAUGHT IN FABRIC VISUALIZER - DECODE: Unknown 2D axis action bit {}",
        static_cast<uint32_t>(action));
}

ChipRoutingIdentity decode_chip_identity(const routing_l1_info_t& table) {
    return ChipRoutingIdentity{
        .mesh_id = table.my_mesh_id,
        .device_id = table.my_device_id,
        .mesh_coord = {table.my_mesh_coord_y, table.my_mesh_coord_x},
        .mesh_shape = {table.mesh_y_size, table.mesh_x_size},
    };
}

// The first hop to each chip of the router's mesh, by chip id. Past the mesh's chips the table's entries are unwritten.
std::vector<std::optional<DirectionTableEntry>> decode_intra_mesh_direction_table(
    const routing_l1_info_t& table, const manifest::Mesh& mesh) {
    const uint64_t num_chips = std::accumulate(mesh.shape.begin(), mesh.shape.end(), uint64_t{1}, std::multiplies<>{});
    const auto num_entries = static_cast<uint32_t>(std::min<uint64_t>(num_chips, MAX_MESH_SIZE));
    std::vector<std::optional<DirectionTableEntry>> out;
    out.reserve(num_entries);
    for (uint32_t chip = 0; chip < num_entries; ++chip) {
        out.push_back(decode_direction_table_entry(table.intra_mesh_direction_table.get_original_direction(chip)));
    }
    return out;
}

// The first hop to each mesh with a route entry: unwritten entries are left out.
std::map<std::string, std::optional<DirectionTableEntry>> decode_inter_mesh_direction_table(
    const routing_l1_info_t& table) {
    std::map<std::string, std::optional<DirectionTableEntry>> out;
    for (uint32_t mesh = 0; mesh < MAX_NUM_MESHES; ++mesh) {
        const uint8_t direction = table.inter_mesh_direction_table.get_original_direction(mesh);
        if (direction != eth_chan_magic_values::INVALID_ROUTING_TABLE_ENTRY) {
            out.emplace(std::to_string(mesh), decode_direction_table_entry(direction));
        }
    }
    return out;
}

// The chip to leave this mesh from, to each mesh with one.
std::map<std::string, uint8_t> decode_2d_exit_node_table(const routing_l1_info_t& table) {
    std::map<std::string, uint8_t> out;
    for (uint32_t mesh = 0; mesh < MAX_NUM_MESHES; ++mesh) {
        if (table.exit_node_table[mesh] != eth_chan_magic_values::INVALID_ROUTING_TABLE_ENTRY) {
            out.emplace(std::to_string(mesh), table.exit_node_table[mesh]);
        }
    }
    return out;
}

// `edge_count` edges of one axis's tree, from `region`, in stored order.
std::vector<McastTreeEdge> decode_2d_mcast_tree(const uint8_t* region, uint32_t edge_count, Fabric2DAxis axis) {
    std::vector<McastTreeEdge> out;
    out.reserve(edge_count);
    for (uint32_t edge = 0; edge < edge_count; ++edge) {
        const uint16_t packed = Routing2DCodec::get_mcast_tree_edge(region, edge);
        out.push_back(McastTreeEdge{
            .child = static_cast<uint32_t>(Routing2DCodec::mcast_edge_child(packed)),
            .parent = static_cast<uint32_t>(Routing2DCodec::mcast_edge_parent(packed)),
            .direction = decode_2d_axis_code(axis, Routing2DCodec::mcast_edge_output(packed)),
        });
    }
    return out;
}

// This chip's Y tree, then its X tree, which follows the Y tree's edges. Null when the table's shape can't be a 2D one.
std::optional<McastTrees2d> decode_2d_mcast_trees(const routing_l1_info_t& table) {
    const uint32_t y_size = table.mesh_y_size;
    const uint32_t x_size = table.mesh_x_size;
    if (!is_valid_2d_route_table_shape(y_size, x_size)) {
        return std::nullopt;
    }
    const uint8_t* y_tree = table.route_table_2d.mcast_trees;
    const uint8_t* x_tree = y_tree + Routing2DCodec::mcast_tree_x_offset(y_size);
    return McastTrees2d{
        .y = decode_2d_mcast_tree(y_tree, Routing2DCodec::mcast_tree_edge_count(y_size), Fabric2DAxis::Y),
        .x = decode_2d_mcast_tree(x_tree, Routing2DCodec::mcast_tree_edge_count(x_size), Fabric2DAxis::X),
    };
}

// The action vectors: `y` and `x`, each a row per destination coordinate, each row a step per current coordinate. Null
// when the table's shape can't be a 2D one.
std::optional<ActionVectors2d> decode_2d_action_vectors(const routing_l1_info_t& table) {
    const uint32_t y_size = table.mesh_y_size;
    const uint32_t x_size = table.mesh_x_size;
    if (!is_valid_2d_route_table_shape(y_size, x_size)) {
        return std::nullopt;
    }
    const uint8_t* vectors = table.route_table_2d.action_vectors;
    ActionVectors2d out;
    out.y.reserve(y_size);
    for (uint32_t dst_y = 0; dst_y < y_size; ++dst_y) {
        const uint8_t* row = Routing2DCodec::y_row(vectors, y_size, dst_y);
        std::vector<AxisCode2d> steps;
        steps.reserve(y_size);
        for (uint32_t cur_y = 0; cur_y < y_size; ++cur_y) {
            steps.push_back(decode_2d_axis_code(Fabric2DAxis::Y, Routing2DCodec::get_action_2bit(row, cur_y)));
        }
        out.y.push_back(std::move(steps));
    }
    out.x.reserve(x_size);
    for (uint32_t dst_x = 0; dst_x < x_size; ++dst_x) {
        const uint8_t* row = Routing2DCodec::x_row(vectors, y_size, x_size, dst_x);
        std::vector<AxisCode2d> steps;
        steps.reserve(x_size);
        for (uint32_t cur_x = 0; cur_x < x_size; ++cur_x) {
            steps.push_back(decode_2d_axis_code(Fabric2DAxis::X, Routing2DCodec::get_action_2bit(row, cur_x)));
        }
        out.x.push_back(std::move(steps));
    }
    return out;
}

// One 1D entry's hop actions, hop 0 first, up to the first NOOP. The entry is `num_words` little-endian words, each
// holding BASE_HOPS hops of FIELD_WIDTH bits, LSB first, as the router consumes them.
std::vector<RoutingFieldsConstants::LowLatency::HopAction> decode_1d_path_entry_actions(
    const uint8_t* entry, uint32_t num_words) {
    using LowLatency = RoutingFieldsConstants::LowLatency;
    std::vector<LowLatency::HopAction> actions;
    for (uint32_t hop = 0; hop < num_words * LowLatency::BASE_HOPS; ++hop) {
        const uint32_t bit = hop * LowLatency::FIELD_WIDTH;
        const uint32_t action = (entry[bit / 8] >> (bit % 8)) & LowLatency::FIELD_MASK;
        if (action == LowLatency::NOOP) {
            break;
        }
        actions.push_back(static_cast<LowLatency::HopAction>(action));
    }
    return actions;
}

// The 1D path table: each nonzero entry's index (its position in the table, which is the distance to its destination),
// hop count (how many actions it holds, at most what the entry's words fit) and actions, and how many entries are zero.
// Null when the manifest has no 1D stride.
std::optional<PathTable1d> decode_1d_path_table(const routing_l1_info_t& table, const ValueContext& context) {
    if (!context.rank.facts.fabric.routing_1d_extension_words.has_value()) {
        return std::nullopt;
    }
    const uint32_t num_words = 1 + *context.rank.facts.fabric.routing_1d_extension_words;
    const uint32_t stride_bytes = num_words * sizeof(uint32_t);
    const uint32_t num_entries = std::min<uint32_t>(
        MAX_CHIPS_LOWLAT_1D, sizeof(table.routing_path_table_1d.paths) / std::max<uint32_t>(stride_bytes, 1));
    PathTable1d out;
    for (uint32_t index = 0; index < num_entries; ++index) {
        const uint8_t* entry = table.routing_path_table_1d.paths + index * stride_bytes;
        if (std::all_of(entry, entry + stride_bytes, [](uint8_t byte) { return byte == 0; })) {
            ++out.num_zero_entries;
            continue;
        }
        std::vector<RoutingFieldsConstants::LowLatency::HopAction> actions =
            decode_1d_path_entry_actions(entry, num_words);
        const size_t hops = actions.size();
        out.entries.push_back(PathTable1dEntry{.index = index, .hops = hops, .actions = std::move(actions)});
    }
    return out;
}

}  // namespace

ChipRoutingTable decode_chip_routing_table(const routing_l1_info_t& table, const ValueContext& context) {
    RoutingTableMode mode = context.rank.facts.fabric.is_2d_routing
                                ? RoutingTableMode(RoutingTable2d{
                                      .exit_nodes = decode_2d_exit_node_table(table),
                                      .action_vectors = decode_2d_action_vectors(table),
                                      .multicast_trees = decode_2d_mcast_trees(table),
                                  })
                                : RoutingTableMode(RoutingTable1d{.path_table = decode_1d_path_table(table, context)});
    return ChipRoutingTable{
        .identity = decode_chip_identity(table),
        .intra_mesh_directions = decode_intra_mesh_direction_table(table, context.mesh),
        .inter_mesh_directions = decode_inter_mesh_direction_table(table),
        .mode = std::move(mode),
    };
}

}  // namespace tt::tt_fabric::decode
