// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "mcast_reverse_tree.hpp"

#include <algorithm>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>

#include "hostdev/fabric_common.h"
#include "routing_2d_table_builder.hpp"
#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"

namespace tt::tt_fabric {

namespace {

constexpr int kUnset = -1;

std::string dir_name(RoutingDirection direction) { return std::string(enchantum::to_string(direction)); }

}  // namespace

std::optional<McastReverseTree> build_mcast_reverse_tree(
    const MeshGraph& mesh_graph, MeshId mesh_id, const AxisRouteTopology& topo, int root, std::string* failure) {
    const int len = topo.axis_len;
    const auto fail = [&](std::string message) -> std::optional<McastReverseTree> {
        if (failure != nullptr) {
            *failure = std::move(message);
        }
        return std::nullopt;
    };

    if (len <= 0 || root < 0 || root >= len) {
        return fail(fmt::format("root {} is out of range for an axis of length {}", root, len));
    }

    std::vector<int> parent(len, kUnset);
    std::vector<RoutingDirection> parent_output(len, RoutingDirection::NONE);

    McastReverseTree tree;
    tree.root = root;
    tree.axis_dim = topo.axis_dim;
    tree.axis_len = len;

    // Walk the canonical route to every destination and record each hop as a child->parent edge.
    // A single-parent tree cannot enter one row from different predecessors, checked hop by hop.
    for (int dst = 0; dst < len; dst++) {
        if (dst == root) {
            continue;
        }
        int cur = root;
        for (int guard = 0; cur != dst; guard++) {
            if (guard > len) {
                return fail(fmt::format("the canonical route {} -> {} did not arrive within {} hops", root, dst, len));
            }
            const int next = topo.next_row(cur, dst);
            if (next < 0 || next >= len || next == cur) {
                return fail(fmt::format(
                    "the canonical next row from {} toward {} is {}, which is not a distinct row on this axis",
                    cur,
                    dst,
                    next));
            }
            const auto direction = axis_edge_direction(mesh_graph, mesh_id, topo.axis_dim, 0, cur, next);
            if (!direction.has_value()) {
                return fail(fmt::format(
                    "the canonical route {} -> {} takes the hop {} -> {}, but the mesh declares no edge between those "
                    "rows",
                    root,
                    dst,
                    cur,
                    next));
            }
            if (parent[next] == kUnset) {
                parent[next] = cur;
                parent_output[next] = *direction;
                tree.edges.push_back(McastTreeEdge{next, cur, *direction});
            } else if (parent[next] != cur || parent_output[next] != *direction) {
                return fail(fmt::format(
                    "row {} is entered two ways -- from {} via {}, and from {} via {} on the route to {}. T({}) is not "
                    "a single-parent tree, so one reverse pass cannot reproduce these routes",
                    next,
                    parent[next],
                    dir_name(parent_output[next]),
                    cur,
                    dir_name(*direction),
                    dst,
                    root));
            }
            cur = next;
        }
    }

    if (parent[root] != kUnset) {
        return fail(
            fmt::format("the root {} has a parent ({}), so it is not the source of the tree", root, parent[root]));
    }
    for (int row = 0; row < len; row++) {
        if (row != root && parent[row] == kUnset) {
            return fail(fmt::format("row {} is never entered, so it is unreachable from root {}", row, root));
        }
    }
    if (static_cast<int>(tree.edges.size()) != len - 1) {
        return fail(fmt::format(
            "T({}) has {} edges, but a single-parent tree over {} rows has exactly {}",
            root,
            tree.edges.size(),
            len,
            len - 1));
    }

    // Depth also serves as the acyclicity check: a row that cannot reach the root by following parents
    // is in a cycle, which the guard catches. Depth then orders the edge list.
    std::vector<int> depth(len, kUnset);
    depth[root] = 0;
    for (int row = 0; row < len; row++) {
        std::vector<int> pending;
        int cur = row;
        for (int guard = 0; depth[cur] == kUnset; guard++) {
            if (guard > len) {
                return fail(fmt::format(
                    "following parents from row {} never reaches root {}; T({}) has a cycle", row, root, root));
            }
            pending.push_back(cur);
            cur = parent[cur];
        }
        int current_depth = depth[cur];
        for (const int node : std::views::reverse(pending)) {
            depth[node] = ++current_depth;
        }
    }

    // Descendants before ancestors: the worker's single pass propagates `needed` upward, so every edge
    // below a row must come before the edge above it. Ties are independent subtrees, so order is free.
    std::stable_sort(tree.edges.begin(), tree.edges.end(), [&depth](const McastTreeEdge& a, const McastTreeEdge& b) {
        return depth[a.child] > depth[b.child];
    });

    return tree;
}

std::uint8_t mcast_action_bit(RoutingDirection direction) {
    switch (direction) {
        case RoutingDirection::N: return Routing2DCodec::ACTION_NORTH;
        case RoutingDirection::S: return Routing2DCodec::ACTION_SOUTH;
        case RoutingDirection::E: return Routing2DCodec::ACTION_EAST;
        case RoutingDirection::W: return Routing2DCodec::ACTION_WEST;
        case RoutingDirection::Z: return Routing2DCodec::ACTION_Z;
        default: return 0;
    }
}

std::optional<std::vector<std::uint16_t>> pack_mcast_reverse_tree(const McastReverseTree& tree, std::string* failure) {
    const auto fail = [&](std::string message) -> std::optional<std::vector<std::uint16_t>> {
        if (failure != nullptr) {
            *failure = std::move(message);
        }
        return std::nullopt;
    };

    if (tree.axis_len > MCAST_TREE_MAX_AXIS_LEN) {
        return fail(fmt::format(
            "axis length {} exceeds the {}-row bound the 6-bit descriptor fields can address",
            tree.axis_len,
            MCAST_TREE_MAX_AXIS_LEN));
    }

    // An edge hanging off row r must come before the edge entering r, or the device pass reads r's edge
    // before r was marked needed and drops that whole branch.
    std::vector<int> position_of_edge_into(tree.axis_len, -1);
    for (std::size_t i = 0; i < tree.edges.size(); i++) {
        position_of_edge_into[tree.edges[i].child] = static_cast<int>(i);
    }

    std::vector<std::uint16_t> packed;
    packed.reserve(tree.edges.size());

    for (std::size_t i = 0; i < tree.edges.size(); i++) {
        const auto& edge = tree.edges[i];
        if (edge.child < 0 || edge.child >= tree.axis_len || edge.parent < 0 || edge.parent >= tree.axis_len) {
            return fail(fmt::format("edge {} -> {} names a row outside the axis", edge.child, edge.parent));
        }
        const int parent_edge_position = position_of_edge_into[edge.parent];
        if (parent_edge_position >= 0 && parent_edge_position < static_cast<int>(i)) {
            return fail(fmt::format(
                "edge into row {} is serialized at {}, after the edge into its parent {} at {}; the order must be "
                "descendants before ancestors",
                edge.child,
                i,
                edge.parent,
                parent_edge_position));
        }

        const Fabric2DAxis axis = tree.axis_dim == 0 ? Fabric2DAxis::Y : Fabric2DAxis::X;
        std::uint8_t output_code = Routing2DCodec::INVALID_CODE;
        switch (edge.parent_output) {
            case RoutingDirection::N: output_code = Routing2DCodec::encode(axis, eth_chan_directions::NORTH); break;
            case RoutingDirection::S: output_code = Routing2DCodec::encode(axis, eth_chan_directions::SOUTH); break;
            case RoutingDirection::E: output_code = Routing2DCodec::encode(axis, eth_chan_directions::EAST); break;
            case RoutingDirection::W: output_code = Routing2DCodec::encode(axis, eth_chan_directions::WEST); break;
            case RoutingDirection::Z: output_code = Routing2DCodec::encode(axis, eth_chan_directions::Z); break;
            default: break;
        }
        if (output_code == Routing2DCodec::INVALID_CODE) {
            return fail(fmt::format(
                "edge into row {} leaves its parent {}, which the {} axis cannot encode",
                edge.child,
                dir_name(edge.parent_output),
                axis == Fabric2DAxis::Y ? "Y" : "X"));
        }

        packed.push_back(Routing2DCodec::mcast_edge_pack(
            static_cast<std::uint32_t>(edge.child), static_cast<std::uint32_t>(edge.parent), output_code));
    }

    return packed;
}

std::vector<std::uint8_t> encode_mcast_axis_actions(const McastReverseTree& tree, const std::vector<bool>& targets) {
    std::vector<std::uint8_t> actions(tree.axis_len, 0);
    if (static_cast<int>(targets.size()) != tree.axis_len) {
        return actions;
    }

    // `needed` starts as the requested targets and grows toward the root: marking a parent needed
    // carries a target's requirement up its branch without walking the branch.
    std::vector<bool> needed = targets;
    for (const auto& edge : tree.edges) {
        if (needed[edge.child]) {
            actions[edge.parent] |= mcast_action_bit(edge.parent_output);
            needed[edge.parent] = true;
        }
    }
    return actions;
}

std::vector<RoutingDirection> mcast_root_output_directions(
    const MeshGraph& mesh_graph,
    MeshId mesh_id,
    const AxisRouteTopology& y_topo,
    const AxisRouteTopology& x_topo,
    int root_y,
    int root_x,
    int n_hops,
    int s_hops,
    int e_hops,
    int w_hops,
    std::string* failure) {
    const auto y_size = static_cast<std::uint32_t>(y_topo.axis_len);
    const auto x_size = static_cast<std::uint32_t>(x_topo.axis_len);

    std::vector<std::uint8_t> mcast_trees(Routing2DCodec::MCAST_TREE_CAPACITY_BYTES, 0);
    if (!embed_mcast_reverse_trees(mesh_graph, mesh_id, y_topo, x_topo, root_y, root_x, mcast_trees.data(), failure)) {
        return {};
    }

    std::vector<std::uint8_t> maps(y_size + x_size, 0);
    encode_2d_mcast_maps(
        maps.data(),
        mcast_trees.data(),
        y_size,
        x_size,
        static_cast<std::uint32_t>(root_y),
        static_cast<std::uint32_t>(root_x),
        static_cast<std::uint32_t>(n_hops),
        static_cast<std::uint32_t>(s_hops),
        static_cast<std::uint32_t>(e_hops),
        static_cast<std::uint32_t>(w_hops));

    const std::uint8_t root_action = maps[root_y] & Routing2DCodec::ACTION_ETH_MASK;

    // Inverted through mcast_action_bit rather than a second bit-to-direction table.
    std::vector<RoutingDirection> directions;
    for (const auto direction :
         {RoutingDirection::E, RoutingDirection::W, RoutingDirection::N, RoutingDirection::S, RoutingDirection::Z}) {
        if ((root_action & mcast_action_bit(direction)) != 0) {
            directions.push_back(direction);
        }
    }
    return directions;
}

namespace {

void set_mcast_tree_edge(std::uint8_t* region, std::uint32_t index, std::uint16_t packed_edge) {
    const std::uint32_t byte_index = index * Routing2DCodec::MCAST_TREE_EDGE_BYTES;
    region[byte_index] = static_cast<std::uint8_t>(packed_edge & 0xFF);
    region[byte_index + 1] = static_cast<std::uint8_t>((packed_edge >> 8) & 0xFF);
}

// One axis of the embed: build T(root), pack it, and lay the words down at `offset`.
bool embed_one_axis(
    const MeshGraph& mesh_graph,
    MeshId mesh_id,
    const AxisRouteTopology& topo,
    int root,
    std::uint8_t* route_table_2d,
    std::uint32_t offset,
    const char* axis_label,
    std::string* failure) {
    if (root < 0 || root >= topo.axis_len) {
        if (failure != nullptr) {
            *failure = fmt::format("{} root {} is outside axis of length {}", axis_label, root, topo.axis_len);
        }
        return false;
    }

    std::string build_failure;
    auto tree = build_mcast_reverse_tree(mesh_graph, mesh_id, topo, root, &build_failure);
    if (!tree.has_value()) {
        if (failure != nullptr) {
            *failure = fmt::format("{} root {}: {}", axis_label, root, build_failure);
        }
        return false;
    }

    std::string pack_failure;
    auto packed = pack_mcast_reverse_tree(*tree, &pack_failure);
    if (!packed.has_value()) {
        if (failure != nullptr) {
            *failure = fmt::format("{} root {}: {}", axis_label, root, pack_failure);
        }
        return false;
    }

    const auto expected = Routing2DCodec::mcast_tree_edge_count(static_cast<std::uint32_t>(topo.axis_len));
    if (packed->size() != expected) {
        if (failure != nullptr) {
            *failure = fmt::format(
                "{} root {} packed {} edges, but the region holds {}", axis_label, root, packed->size(), expected);
        }
        return false;
    }

    std::uint8_t* region = route_table_2d + offset;
    for (std::uint32_t i = 0; i < expected; i++) {
        set_mcast_tree_edge(region, i, (*packed)[i]);
    }
    return true;
}

}  // namespace

bool embed_mcast_reverse_trees(
    const MeshGraph& mesh_graph,
    MeshId mesh_id,
    const AxisRouteTopology& y_topo,
    const AxisRouteTopology& x_topo,
    int my_y,
    int my_x,
    std::uint8_t* mcast_trees,
    std::string* failure) {
    const auto y_size = static_cast<std::uint32_t>(y_topo.axis_len);
    const auto x_size = static_cast<std::uint32_t>(x_topo.axis_len);

    if (!is_valid_2d_route_table_shape(y_size, x_size)) {
        if (failure != nullptr) {
            *failure = fmt::format(
                "[{},{}] cannot fit the fixed 2D route table: axes must be in [1,{}], the mesh must have at most {} "
                "chips, and its action vectors and multicast trees must fit {} B and {} B",
                y_size,
                x_size,
                Routing2DCodec::MAX_AXIS_SIZE,
                MAX_MESH_SIZE,
                Routing2DCodec::ACTION_VECTOR_CAPACITY_BYTES,
                Routing2DCodec::MCAST_TREE_CAPACITY_BYTES);
        }
        return false;
    }

    return embed_one_axis(mesh_graph, mesh_id, y_topo, my_y, mcast_trees, 0, "Y", failure) &&
           embed_one_axis(
               mesh_graph,
               mesh_id,
               x_topo,
               my_x,
               mcast_trees,
               Routing2DCodec::mcast_tree_x_offset(y_size),
               "X",
               failure);
}

void line_route_table_2d(
    const MeshGraph& mesh_graph,
    MeshId mesh_id,
    int my_y,
    int my_x,
    std::span<std::uint8_t> action_vectors,
    std::span<std::uint8_t> mcast_trees) {
    const auto shape = mesh_graph.get_mesh_shape(mesh_id);
    const auto step = [&](int axis) {
        return [&, axis](std::uint32_t cur, std::uint32_t dst) {
            const int next = static_cast<int>(cur) + (dst > cur ? 1 : -1);
            const auto direction = axis_edge_direction(mesh_graph, mesh_id, axis, 0, static_cast<int>(cur), next);
            TT_FATAL(direction.has_value(), "Mesh M{} dim {} is missing the edge {}-{}", *mesh_id, axis, cur, next);
            return builder::routing_direction_to_eth_direction(*direction);
        };
    };
    TT_FATAL(
        action_vectors.size() == Routing2DCodec::ACTION_VECTOR_CAPACITY_BYTES &&
            mcast_trees.size() == Routing2DCodec::MCAST_TREE_CAPACITY_BYTES,
        "2D route table: {} action-vector and {} multicast-tree bytes",
        action_vectors.size(),
        mcast_trees.size());
    std::fill(action_vectors.begin(), action_vectors.end(), std::uint8_t{0});
    std::fill(mcast_trees.begin(), mcast_trees.end(), std::uint8_t{0});
    TT_FATAL(
        pack_2d_route_vectors(action_vectors.data(), action_vectors.size(), shape[0], shape[1], step(0), step(1)),
        "Mesh M{} shape {}x{} cannot use the 2D route table",
        *mesh_id,
        shape[0],
        shape[1]);
    std::string failure;
    TT_FATAL(
        embed_mcast_reverse_trees(
            mesh_graph,
            mesh_id,
            derive_line_axis_topology(mesh_graph, mesh_id, 0),
            derive_line_axis_topology(mesh_graph, mesh_id, 1),
            my_y,
            my_x,
            mcast_trees.data(),
            &failure),
        "Mesh M{} chip ({}, {}): {}",
        *mesh_id,
        my_y,
        my_x,
        failure);
}

}  // namespace tt::tt_fabric
