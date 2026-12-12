// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Route -> peer mask translation for the linear (1D) and mesh (2D) fabric APIs on Saturn. Compiled for both the
// device API implementations and host gtests, so this header uses only <cstdint> and router_types.hpp.
//
// Saturn reaches every fabric node in one hop (AllToAll): a route never changes how a destination is reached, only how
// it is named. The linear and mesh APIs name destinations relative to the sender (hop counts along a direction, or a
// multicast rectangle), so each call translates its route into a peer mask (bit i = fabric node i) from the sender's
// own node and the system's logical shape (LogicalTopology), then hands the mask to the Saturn a2a implementation.
//
// Logical shape: nodes are numbered row-major on an ns_dim x ew_dim grid, node = row * ew_dim + col (the mesh API's
// chip id). A line (1D Linear / Ring) is 1 x num_nodes. Directions are numbered as eth_chan_directions:
//   East  = col + 1     West  = col - 1     North = row - 1     South = row + 1
// An axis that wraps (kWrapEastWest: ring along a row / 1D Ring; kWrapNorthSouth: ring along a column; both: torus)
// takes every step modulo its length; on an axis that does not wrap, a route that walks off the edge is invalid.
//
// Every translation returns 0 for an invalid route (bad shape, sender outside the shape, zero hops / range, a step off
// an unwrapped edge, an unknown direction, a destination outside the mesh). No valid route names no node, so 0 is
// never a valid result.

#include <cstdint>

#include "tt_metal/fabric/hw/inc/saturn/router_types.hpp"

namespace tt::tt_fabric::saturn {

// Directions, numbered as eth_chan_directions (EAST = 0, WEST = 1, NORTH = 2, SOUTH = 3).
constexpr uint8_t kRouteEast = 0;
constexpr uint8_t kRouteWest = 1;
constexpr uint8_t kRouteNorth = 2;
constexpr uint8_t kRouteSouth = 3;

// LogicalTopology::wrap bits.
constexpr uint32_t kWrapEastWest = 1u << 0;
constexpr uint32_t kWrapNorthSouth = 1u << 1;

struct LogicalTopology {
    uint32_t num_nodes;
    uint16_t ew_dim;  // columns
    uint16_t ns_dim;  // rows
    uint32_t wrap;    // kWrapEastWest | kWrapNorthSouth
};

// A 1D line (Linear, or Ring when `ring`) of num_nodes nodes: 1 x num_nodes, East = increasing node id.
constexpr LogicalTopology line_topology(uint32_t num_nodes, bool ring) {
    return {num_nodes, static_cast<uint16_t>(num_nodes), 1, ring ? kWrapEastWest : 0u};
}

// A 2D mesh of ns_dim rows by ew_dim columns (Mesh, or Torus when both axes wrap).
constexpr LogicalTopology mesh_topology(uint16_t ns_dim, uint16_t ew_dim, uint32_t wrap) {
    return {static_cast<uint32_t>(ns_dim) * ew_dim, ew_dim, ns_dim, wrap};
}

constexpr bool is_valid_topology(const LogicalTopology& t) {
    return t.ew_dim > 0 && t.ns_dim > 0 && t.num_nodes == static_cast<uint32_t>(t.ew_dim) * t.ns_dim &&
           t.num_nodes <= kMaxFabricNodes && (t.wrap & ~(kWrapEastWest | kWrapNorthSouth)) == 0;
}

namespace route_detail {

constexpr int32_t kOffEdge = -1;

// The position `hops` steps from `pos` along an axis of `len` positions, toward 0 when `decreasing`. kOffEdge when the
// step leaves an axis that does not wrap.
constexpr int32_t walk(uint32_t pos, uint32_t len, uint32_t hops, bool decreasing, bool wrap) {
    if (wrap) {
        const uint32_t steps = hops % len;
        return static_cast<int32_t>(decreasing ? (pos + len - steps) % len : (pos + steps) % len);
    }
    if (decreasing) {
        return hops <= pos ? static_cast<int32_t>(pos - hops) : kOffEdge;
    }
    return pos + hops < len ? static_cast<int32_t>(pos + hops) : kOffEdge;
}

constexpr uint32_t node_bit(uint32_t row, uint32_t col, uint32_t ew_dim) { return 1u << (row * ew_dim + col); }

}  // namespace route_detail

// 1D multicast: the nodes start_distance .. start_distance + range - 1 hops from `self` along `direction`. A 1D unicast
// is range 1 at start_distance num_hops. On a ring a distance that is a multiple of the ring length names `self`.
constexpr uint32_t line_peer_mask(
    const LogicalTopology& t, uint32_t self, uint8_t direction, uint32_t start_distance, uint32_t range) {
    if (!is_valid_topology(t) || self >= t.num_nodes || start_distance == 0 || range == 0 || direction > kRouteSouth) {
        return 0;
    }
    const uint32_t row = self / t.ew_dim;
    const uint32_t col = self % t.ew_dim;
    const bool along_row = direction == kRouteEast || direction == kRouteWest;
    const bool decreasing = direction == kRouteWest || direction == kRouteNorth;
    const uint32_t pos = along_row ? col : row;
    const uint32_t len = along_row ? t.ew_dim : t.ns_dim;
    const bool wrap = (t.wrap & (along_row ? kWrapEastWest : kWrapNorthSouth)) != 0;
    uint32_t mask = 0;
    for (uint32_t k = start_distance; k < start_distance + range; k++) {
        const int32_t p = route_detail::walk(pos, len, k, decreasing, wrap);
        if (p == route_detail::kOffEdge) {
            return 0;
        }
        mask |= along_row ? route_detail::node_bit(row, static_cast<uint32_t>(p), t.ew_dim)
                          : route_detail::node_bit(static_cast<uint32_t>(p), col, t.ew_dim);
    }
    return mask;
}

constexpr uint32_t line_unicast_peer_mask(const LogicalTopology& t, uint32_t self, uint8_t direction, uint32_t hops) {
    return line_peer_mask(t, self, direction, hops, 1);
}

// 2D unicast: the chip dst_dev_id (= row * ew_dim + col) of mesh dst_mesh_id. Saturn is one mesh (mesh id 0). A
// destination that is the sender itself is valid: the a2a layer writes it locally.
constexpr uint32_t mesh_unicast_peer_mask(const LogicalTopology& t, uint32_t dst_dev_id, uint32_t dst_mesh_id) {
    if (!is_valid_topology(t) || dst_mesh_id != 0 || dst_dev_id >= t.num_nodes) {
        return 0;
    }
    return 1u << dst_dev_id;
}

// 2D multicast (MeshMcastRange): the rectangle the 2D action-map encoder (encode_2d_mcast_maps) delivers to for a
// same-mesh send, measured from the sender:
//   rows    the sender's row when n == s == 0; otherwise the rows 1..n north and 1..s south of it
//   columns the sender's column, plus the columns 1..e east and 1..w west of it
// and every chip in rows x columns is a destination except the sender itself, which receives only when a walk wraps
// around onto it (a ring/torus extent of a full axis length or more): a row walk landing on its own row, or (with no
// row walk) a column walk landing on its own column. A route with no destination (all extents 0) is invalid. The mesh
// API's anchor (dst_dev_id) does not move a same-mesh rectangle; the encoder keeps it only for inter-mesh sends, which
// Saturn has none of.
constexpr uint32_t mesh_mcast_peer_mask(
    const LogicalTopology& t, uint32_t self, uint32_t e, uint32_t w, uint32_t n, uint32_t s) {
    if (!is_valid_topology(t) || self >= t.num_nodes) {
        return 0;
    }
    const uint32_t row = self / t.ew_dim;
    const uint32_t col = self % t.ew_dim;
    const bool wrap_ew = (t.wrap & kWrapEastWest) != 0;
    const bool wrap_ns = (t.wrap & kWrapNorthSouth) != 0;

    // Row and column sets as bitmaps (at most kMaxFabricNodes positions per axis).
    uint32_t rows = 0;
    uint32_t walked_rows = 0;
    if (n == 0 && s == 0) {
        rows = 1u << row;
    }
    for (uint32_t k = 1; k <= n + s; k++) {
        const bool north = k <= n;
        const int32_t p = route_detail::walk(row, t.ns_dim, north ? k : k - n, north, wrap_ns);
        if (p == route_detail::kOffEdge) {
            return 0;
        }
        walked_rows |= 1u << static_cast<uint32_t>(p);
    }
    rows |= walked_rows;

    uint32_t cols = 1u << col;
    uint32_t walked_cols = 0;
    for (uint32_t k = 1; k <= e + w; k++) {
        const bool west = k > e;
        const int32_t p = route_detail::walk(col, t.ew_dim, west ? k - e : k, west, wrap_ew);
        if (p == route_detail::kOffEdge) {
            return 0;
        }
        walked_cols |= 1u << static_cast<uint32_t>(p);
    }
    cols |= walked_cols;

    uint32_t mask = 0;
    for (uint32_t r = 0; r < t.ns_dim; r++) {
        if (((rows >> r) & 1u) == 0) {
            continue;
        }
        for (uint32_t c = 0; c < t.ew_dim; c++) {
            if (((cols >> c) & 1u) != 0) {
                mask |= route_detail::node_bit(r, c, t.ew_dim);
            }
        }
    }
    const bool self_reached =
        ((walked_rows >> row) & 1u) != 0 || (n == 0 && s == 0 && ((walked_cols >> col) & 1u) != 0);
    if (!self_reached) {
        mask &= ~(1u << self);
    }
    return mask;
}

}  // namespace tt::tt_fabric::saturn
