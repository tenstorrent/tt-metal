// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only tests for the Saturn route -> peer mask translation (route_translation.hpp) that the linear (1D) and mesh
// (2D) fabric APIs use on Saturn, and for the logical-shape words of the worker connection record. No device is opened.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include "fabric/hw/inc/saturn/route_translation.hpp"
#include "fabric/hw/inc/saturn/router_types.hpp"

namespace tt::tt_fabric::saturn {
namespace {

uint32_t bits(std::initializer_list<uint32_t> nodes) {
    uint32_t mask = 0;
    for (uint32_t n : nodes) {
        mask |= 1u << n;
    }
    return mask;
}

// ---- Worker connection record: the logical-shape words live in what were reserved words ----

TEST(SaturnWorkerRecord, TopologyWordsLayout) {
    EXPECT_EQ(sizeof(SaturnWorkerConnectionL1), 128u) << "record size unchanged (MEM_T6_NEO_WORKER_CONN_STRIDE)";
    EXPECT_EQ(offsetof(SaturnWorkerConnectionL1, local_node), 32u);
    EXPECT_EQ(offsetof(SaturnWorkerConnectionL1, num_nodes), 36u);
    EXPECT_EQ(offsetof(SaturnWorkerConnectionL1, mesh_ew_dim), 40u);
    EXPECT_EQ(offsetof(SaturnWorkerConnectionL1, mesh_ns_dim), 42u);
    EXPECT_EQ(offsetof(SaturnWorkerConnectionL1, mesh_wrap), 44u);
    EXPECT_EQ(offsetof(SaturnWorkerConnectionL1, reserved), 48u);
    EXPECT_EQ(sizeof(SaturnWorkerConnectionL1::reserved), 16u);
    EXPECT_EQ(offsetof(SaturnWorkerConnectionL1, header_staging), 64u) << "staging stays 16 B aligned at 64";
    EXPECT_EQ(offsetof(SaturnWorkerConnectionL1, free_slots) % 16, 0u);
}

// ---- Logical shapes ----

TEST(SaturnLogicalTopology, Shapes) {
    constexpr LogicalTopology line = line_topology(8, false);
    static_assert(line.num_nodes == 8 && line.ew_dim == 8 && line.ns_dim == 1 && line.wrap == 0);
    constexpr LogicalTopology ring = line_topology(4, true);
    static_assert(ring.wrap == kWrapEastWest);
    constexpr LogicalTopology mesh = mesh_topology(2, 4, 0);
    static_assert(mesh.num_nodes == 8 && mesh.ew_dim == 4 && mesh.ns_dim == 2);
    EXPECT_TRUE(is_valid_topology(line));
    EXPECT_TRUE(is_valid_topology(ring));
    EXPECT_TRUE(is_valid_topology(mesh));
    EXPECT_TRUE(is_valid_topology(mesh_topology(2, 2, kWrapEastWest | kWrapNorthSouth)));
    EXPECT_TRUE(is_valid_topology(mesh_topology(4, 8, 0))) << "32 nodes is the peer-mask limit";
}

TEST(SaturnLogicalTopology, InvalidShapes) {
    EXPECT_FALSE(is_valid_topology(LogicalTopology{}));
    EXPECT_FALSE(is_valid_topology(LogicalTopology{8, 4, 1, 0})) << "num_nodes != ew * ns";
    EXPECT_FALSE(is_valid_topology(LogicalTopology{0, 0, 1, 0}));
    EXPECT_FALSE(is_valid_topology(mesh_topology(3, 11, 0))) << "33 nodes exceed the peer mask";
    EXPECT_FALSE(is_valid_topology(LogicalTopology{4, 4, 1, 4})) << "unknown wrap bit";
    // Every translation refuses an invalid shape.
    const LogicalTopology bad{8, 4, 1, 0};
    EXPECT_EQ(line_unicast_peer_mask(bad, 0, kRouteEast, 1), 0u);
    EXPECT_EQ(line_peer_mask(bad, 0, kRouteEast, 1, 2), 0u);
    EXPECT_EQ(mesh_unicast_peer_mask(bad, 1, 0), 0u);
    EXPECT_EQ(mesh_mcast_peer_mask(bad, 0, 1, 0, 0, 0), 0u);
}

// ---- 1D unicast (num_hops along a direction) ----

TEST(SaturnLineRoute, UnicastHopsBothDirections) {
    const LogicalTopology t = line_topology(8, false);
    EXPECT_EQ(line_unicast_peer_mask(t, 3, kRouteEast, 1), bits({4}));
    EXPECT_EQ(line_unicast_peer_mask(t, 3, kRouteEast, 4), bits({7}));
    EXPECT_EQ(line_unicast_peer_mask(t, 3, kRouteWest, 1), bits({2}));
    EXPECT_EQ(line_unicast_peer_mask(t, 3, kRouteWest, 3), bits({0}));
    EXPECT_EQ(line_unicast_peer_mask(t, 0, kRouteEast, 7), bits({7})) << "end to end";
    EXPECT_EQ(line_unicast_peer_mask(t, 7, kRouteWest, 7), bits({0}));
}

TEST(SaturnLineRoute, UnicastOffTheEndIsInvalidOnALine) {
    const LogicalTopology t = line_topology(8, false);
    EXPECT_EQ(line_unicast_peer_mask(t, 3, kRouteEast, 5), 0u);
    EXPECT_EQ(line_unicast_peer_mask(t, 3, kRouteWest, 4), 0u);
    EXPECT_EQ(line_unicast_peer_mask(t, 7, kRouteEast, 1), 0u) << "east end";
    EXPECT_EQ(line_unicast_peer_mask(t, 0, kRouteWest, 1), 0u) << "west end";
}

TEST(SaturnLineRoute, UnicastRingWraps) {
    const LogicalTopology t = line_topology(4, true);
    EXPECT_EQ(line_unicast_peer_mask(t, 3, kRouteEast, 1), bits({0}));
    EXPECT_EQ(line_unicast_peer_mask(t, 0, kRouteWest, 1), bits({3}));
    EXPECT_EQ(line_unicast_peer_mask(t, 1, kRouteWest, 3), bits({2}));
    EXPECT_EQ(line_unicast_peer_mask(t, 1, kRouteEast, 6), bits({3})) << "more than one lap";
    EXPECT_EQ(line_unicast_peer_mask(t, 2, kRouteEast, 4), bits({2})) << "a full lap lands on the sender";
}

TEST(SaturnLineRoute, InvalidUnicastArguments) {
    const LogicalTopology t = line_topology(8, true);
    EXPECT_EQ(line_unicast_peer_mask(t, 3, kRouteEast, 0), 0u) << "zero hops";
    EXPECT_EQ(line_unicast_peer_mask(t, 8, kRouteEast, 1), 0u) << "sender outside the shape";
    EXPECT_EQ(line_unicast_peer_mask(t, 3, 4, 1), 0u) << "unknown direction";
    EXPECT_EQ(line_unicast_peer_mask(t, 3, kRouteNorth, 1), 0u) << "a 1 x N line has no north";
    EXPECT_EQ(line_unicast_peer_mask(t, 3, kRouteSouth, 1), 0u) << "a 1 x N line has no south";
}

// ---- 1D multicast (start_distance + range) ----

TEST(SaturnLineRoute, MulticastStartAndRange) {
    const LogicalTopology t = line_topology(8, false);
    EXPECT_EQ(line_peer_mask(t, 2, kRouteEast, 1, 3), bits({3, 4, 5}));
    EXPECT_EQ(line_peer_mask(t, 2, kRouteEast, 2, 3), bits({4, 5, 6})) << "start hop skips the first neighbor";
    EXPECT_EQ(line_peer_mask(t, 5, kRouteWest, 1, 5), bits({0, 1, 2, 3, 4}));
    EXPECT_EQ(line_peer_mask(t, 5, kRouteWest, 3, 2), bits({1, 2}));
    EXPECT_EQ(line_peer_mask(t, 0, kRouteEast, 1, 7), bits({1, 2, 3, 4, 5, 6, 7})) << "the whole line";
}

TEST(SaturnLineRoute, MulticastPastTheEndIsInvalid) {
    const LogicalTopology t = line_topology(8, false);
    EXPECT_EQ(line_peer_mask(t, 2, kRouteEast, 1, 6), 0u);
    EXPECT_EQ(line_peer_mask(t, 2, kRouteWest, 2, 2), 0u);
    EXPECT_EQ(line_peer_mask(t, 2, kRouteEast, 0, 2), 0u) << "start distance 0 names the sender";
    EXPECT_EQ(line_peer_mask(t, 2, kRouteEast, 1, 0), 0u) << "empty range";
}

TEST(SaturnLineRoute, MulticastRingWraps) {
    const LogicalTopology t = line_topology(8, true);
    EXPECT_EQ(line_peer_mask(t, 6, kRouteEast, 1, 4), bits({7, 0, 1, 2}));
    EXPECT_EQ(line_peer_mask(t, 1, kRouteWest, 1, 3), bits({0, 7, 6}));
    // Full ring (every other node in one direction) and half ring.
    EXPECT_EQ(line_peer_mask(t, 3, kRouteEast, 1, 7), 0xFFu & ~bits({3}));
    EXPECT_EQ(line_peer_mask(t, 3, kRouteWest, 1, 4), bits({2, 1, 0, 7}));
    EXPECT_EQ(line_peer_mask(t, 3, kRouteEast, 1, 8), 0xFFu) << "a full lap includes the sender";
}

TEST(SaturnLineRoute, LinesAlongMeshColumns) {
    // 1D routes on a 2D shape walk the sender's row (E/W) or column (N/S).
    const LogicalTopology t = mesh_topology(4, 2, 0);  // 4 rows x 2 columns, node = row * 2 + col
    EXPECT_EQ(line_unicast_peer_mask(t, 1, kRouteSouth, 3), bits({7}));
    EXPECT_EQ(line_unicast_peer_mask(t, 6, kRouteNorth, 3), bits({0}));
    EXPECT_EQ(line_peer_mask(t, 0, kRouteSouth, 1, 3), bits({2, 4, 6}));
    EXPECT_EQ(line_unicast_peer_mask(t, 2, kRouteEast, 1), bits({3}));
    EXPECT_EQ(line_unicast_peer_mask(t, 3, kRouteEast, 1), 0u) << "rows do not wrap";
    const LogicalTopology torus = mesh_topology(4, 2, kWrapEastWest | kWrapNorthSouth);
    EXPECT_EQ(line_unicast_peer_mask(torus, 1, kRouteNorth, 1), bits({7}));
    EXPECT_EQ(line_unicast_peer_mask(torus, 3, kRouteEast, 1), bits({2}));
}

// ---- 2D unicast ----

TEST(SaturnMeshRoute, UnicastChipIdIsRowMajor) {
    const LogicalTopology t = mesh_topology(2, 4, 0);
    for (uint32_t dev = 0; dev < 8; dev++) {
        EXPECT_EQ(mesh_unicast_peer_mask(t, dev, 0), 1u << dev);
    }
    EXPECT_EQ(mesh_unicast_peer_mask(t, 8, 0), 0u) << "outside the mesh";
    EXPECT_EQ(mesh_unicast_peer_mask(t, 3, 1), 0u) << "Saturn is mesh 0 only";
}

// ---- 2D multicast (MeshMcastRange e/w/n/s from the sender) ----

TEST(SaturnMeshRoute, MulticastLineBranches) {
    const LogicalTopology t = mesh_topology(2, 4, 0);  // rows {0: 0..3, 1: 4..7}
    EXPECT_EQ(mesh_mcast_peer_mask(t, 1, 2, 0, 0, 0), bits({2, 3})) << "E-only";
    EXPECT_EQ(mesh_mcast_peer_mask(t, 2, 0, 2, 0, 0), bits({1, 0})) << "W-only";
    EXPECT_EQ(mesh_mcast_peer_mask(t, 1, 0, 0, 0, 1), bits({5})) << "S trunk only";
    EXPECT_EQ(mesh_mcast_peer_mask(t, 5, 0, 0, 1, 0), bits({1})) << "N trunk only";
}

TEST(SaturnMeshRoute, MulticastTrunksWithTeeth) {
    const LogicalTopology t = mesh_topology(4, 4, 0);  // node = row * 4 + col
    // Sender (1, 1) = 5. S trunk of 2 rows with one tooth each way: rows 2..3 x cols 0..2.
    EXPECT_EQ(mesh_mcast_peer_mask(t, 5, 1, 1, 0, 2), bits({8, 9, 10, 12, 13, 14}));
    // N trunk of 1 row with 2 teeth east: row 0 x cols 1..3 (the sender's own row is not part of a trunk branch).
    EXPECT_EQ(mesh_mcast_peer_mask(t, 5, 2, 0, 1, 0), bits({1, 2, 3}));
}

TEST(SaturnMeshRoute, MulticastRectanglesAndFullMesh) {
    const LogicalTopology t = mesh_topology(4, 4, 0);
    const uint32_t self = 5;  // (1, 1)
    // A rectangle around the sender: rows 0 and 2..3 (north 1, south 2) x cols 0..3.
    EXPECT_EQ(mesh_mcast_peer_mask(t, self, 2, 1, 1, 2), 0xFFFFu & ~bits({4, 5, 6, 7}));
    // The 4-branch decomposition (E-only, W-only, N with teeth, S with teeth) covers every other chip exactly.
    const uint32_t e = mesh_mcast_peer_mask(t, self, 2, 0, 0, 0);
    const uint32_t w = mesh_mcast_peer_mask(t, self, 0, 1, 0, 0);
    const uint32_t n = mesh_mcast_peer_mask(t, self, 2, 1, 1, 0);
    const uint32_t s = mesh_mcast_peer_mask(t, self, 2, 1, 0, 2);
    EXPECT_EQ(e | w | n | s, 0xFFFFu & ~(1u << self));
    EXPECT_EQ(e & w, 0u);
    EXPECT_EQ(n & s, 0u);
    EXPECT_EQ((e | w) & (n | s), 0u);
}

TEST(SaturnMeshRoute, MulticastEdgesAndCorners) {
    const LogicalTopology t = mesh_topology(2, 4, 0);
    // Corner (0, 0): only east and south exist.
    EXPECT_EQ(mesh_mcast_peer_mask(t, 0, 3, 0, 0, 1), bits({4, 5, 6, 7}));
    EXPECT_EQ(mesh_mcast_peer_mask(t, 0, 0, 1, 0, 0), 0u) << "west of column 0";
    EXPECT_EQ(mesh_mcast_peer_mask(t, 0, 0, 0, 1, 0), 0u) << "north of row 0";
    EXPECT_EQ(mesh_mcast_peer_mask(t, 0, 4, 0, 0, 0), 0u) << "4 hops east of column 0 on a 4-wide mesh";
    // Corner (1, 3) = 7: west and north.
    EXPECT_EQ(mesh_mcast_peer_mask(t, 7, 0, 3, 1, 0), bits({0, 1, 2, 3}));
    EXPECT_EQ(mesh_mcast_peer_mask(t, 7, 0, 0, 0, 1), 0u) << "south of the last row";
}

TEST(SaturnMeshRoute, MulticastTorusWraps) {
    const LogicalTopology t = mesh_topology(2, 4, kWrapEastWest | kWrapNorthSouth);
    EXPECT_EQ(mesh_mcast_peer_mask(t, 3, 2, 0, 0, 0), bits({0, 1})) << "east wraps to column 0";
    EXPECT_EQ(mesh_mcast_peer_mask(t, 0, 0, 1, 1, 0), bits({4, 7})) << "north of row 0 is row 1";
    EXPECT_EQ(mesh_mcast_peer_mask(t, 0, 3, 0, 0, 0), bits({1, 2, 3})) << "full ring east";
}

TEST(SaturnMeshRoute, MulticastSelfExclusionAndFullCycle) {
    const LogicalTopology t = mesh_topology(2, 4, kWrapEastWest | kWrapNorthSouth);
    // The sender is excluded from its own rectangle...
    EXPECT_EQ(mesh_mcast_peer_mask(t, 1, 1, 1, 0, 0), bits({0, 2}));
    // ... unless a walk wraps all the way around onto it.
    EXPECT_EQ(mesh_mcast_peer_mask(t, 1, 4, 0, 0, 0), bits({0, 1, 2, 3})) << "a full row lap returns to the sender";
    EXPECT_EQ(mesh_mcast_peer_mask(t, 1, 0, 0, 2, 0), bits({1, 5})) << "a full column lap returns to the sender";
    EXPECT_EQ(mesh_mcast_peer_mask(t, 1, 0, 0, 0, 0), 0u) << "no extent: no destination";
    EXPECT_EQ(mesh_mcast_peer_mask(t, 8, 1, 0, 0, 0), 0u) << "sender outside the shape";
}

// ---- Exhaustive cross-check against an independent coordinate model ----

struct Coord {
    int32_t row;
    int32_t col;
};

// Reference: steps one chip at a time and records coordinates, with no bit tricks.
bool reference_step(const LogicalTopology& t, Coord& c, int32_t drow, int32_t dcol) {
    c.row += drow;
    c.col += dcol;
    if ((t.wrap & kWrapNorthSouth) != 0) {
        c.row = (c.row + t.ns_dim) % t.ns_dim;
    }
    if ((t.wrap & kWrapEastWest) != 0) {
        c.col = (c.col + t.ew_dim) % t.ew_dim;
    }
    return c.row >= 0 && c.row < t.ns_dim && c.col >= 0 && c.col < t.ew_dim;
}

uint32_t reference_line(const LogicalTopology& t, uint32_t self, uint8_t dir, uint32_t start, uint32_t range) {
    if (start == 0 || range == 0) {
        return 0;
    }
    const int32_t drow = dir == kRouteNorth ? -1 : (dir == kRouteSouth ? 1 : 0);
    const int32_t dcol = dir == kRouteWest ? -1 : (dir == kRouteEast ? 1 : 0);
    Coord c{static_cast<int32_t>(self / t.ew_dim), static_cast<int32_t>(self % t.ew_dim)};
    uint32_t mask = 0;
    for (uint32_t k = 1; k < start + range; k++) {
        if (!reference_step(t, c, drow, dcol)) {
            return 0;
        }
        if (k >= start) {
            mask |= 1u << (c.row * t.ew_dim + c.col);
        }
    }
    return mask;
}

uint32_t reference_mesh(const LogicalTopology& t, uint32_t self, uint32_t e, uint32_t w, uint32_t n, uint32_t s) {
    const Coord origin{static_cast<int32_t>(self / t.ew_dim), static_cast<int32_t>(self % t.ew_dim)};
    // Rows: the sender's row by default, or the rows the N and S walks land on.
    std::set<int32_t> rows;
    bool self_row_walked = false;
    if (n == 0 && s == 0) {
        rows.insert(origin.row);
    }
    for (const auto& [count, drow] : {std::pair{n, -1}, std::pair{s, 1}}) {
        Coord c = origin;
        for (uint32_t k = 0; k < count; k++) {
            if (!reference_step(t, c, drow, 0)) {
                return 0;
            }
            rows.insert(c.row);
            self_row_walked |= c.row == origin.row;
        }
    }
    std::set<int32_t> cols = {origin.col};
    bool self_col_walked = false;
    for (const auto& [count, dcol] : {std::pair{e, 1}, std::pair{w, -1}}) {
        Coord c = origin;
        for (uint32_t k = 0; k < count; k++) {
            if (!reference_step(t, c, 0, dcol)) {
                return 0;
            }
            cols.insert(c.col);
            self_col_walked |= c.col == origin.col;
        }
    }
    uint32_t mask = 0;
    for (int32_t r : rows) {
        for (int32_t c : cols) {
            const bool is_self = r == origin.row && c == origin.col;
            if (!is_self || self_row_walked || (n == 0 && s == 0 && self_col_walked)) {
                mask |= 1u << (r * t.ew_dim + c);
            }
        }
    }
    return mask;
}

std::vector<LogicalTopology> shapes() {
    std::vector<LogicalTopology> out;
    for (uint32_t wrap = 0; wrap < 4; wrap++) {
        out.push_back(mesh_topology(1, 8, wrap & kWrapEastWest));
        out.push_back(mesh_topology(2, 4, wrap));
        out.push_back(mesh_topology(2, 2, wrap));
        out.push_back(mesh_topology(3, 5, wrap));
        out.push_back(mesh_topology(4, 8, wrap));
    }
    return out;
}

TEST(SaturnRouteCrossCheck, EveryLineRouteMatchesTheReference) {
    uint32_t checked = 0;
    for (const LogicalTopology& t : shapes()) {
        for (uint32_t self = 0; self < t.num_nodes; self++) {
            for (uint8_t dir = kRouteEast; dir <= kRouteSouth; dir++) {
                for (uint32_t start = 0; start <= 9; start++) {
                    for (uint32_t range = 0; range <= 9; range++) {
                        ASSERT_EQ(
                            line_peer_mask(t, self, dir, start, range), reference_line(t, self, dir, start, range))
                            << t.ns_dim << "x" << t.ew_dim << " wrap " << t.wrap << " self " << self << " dir "
                            << int(dir) << " start " << start << " range " << range;
                        checked++;
                    }
                }
            }
        }
    }
    EXPECT_GT(checked, 100000u);
}

TEST(SaturnRouteCrossCheck, EveryMeshRouteMatchesTheReference) {
    uint32_t checked = 0;
    for (const LogicalTopology& t : shapes()) {
        for (uint32_t self = 0; self < t.num_nodes; self++) {
            for (uint32_t e = 0; e <= 8; e++) {
                for (uint32_t w = 0; w <= 8; w++) {
                    for (uint32_t n = 0; n <= 4; n++) {
                        for (uint32_t s = 0; s <= 4; s++) {
                            ASSERT_EQ(mesh_mcast_peer_mask(t, self, e, w, n, s), reference_mesh(t, self, e, w, n, s))
                                << t.ns_dim << "x" << t.ew_dim << " wrap " << t.wrap << " self " << self << " e" << e
                                << " w" << w << " n" << n << " s" << s;
                            checked++;
                        }
                    }
                }
            }
        }
    }
    EXPECT_GT(checked, 100000u);
}

// The same destinations named three ways -- 1D hops, 2D chip ids, a 2D rectangle -- give the same peer mask.
TEST(SaturnRouteCrossCheck, LineMeshAndChipIdsAgree) {
    const LogicalTopology t = mesh_topology(2, 4, 0);
    const uint32_t self = 4;  // (1, 0)
    const uint32_t by_hops = line_peer_mask(t, self, kRouteEast, 1, 3);
    const uint32_t by_rect = mesh_mcast_peer_mask(t, self, 3, 0, 0, 0);
    uint32_t by_ids = 0;
    for (uint32_t dev : {5u, 6u, 7u}) {
        by_ids |= mesh_unicast_peer_mask(t, dev, 0);
    }
    EXPECT_EQ(by_hops, bits({5, 6, 7}));
    EXPECT_EQ(by_rect, by_hops);
    EXPECT_EQ(by_ids, by_hops);
    EXPECT_EQ(line_unicast_peer_mask(t, self, kRouteNorth, 1), mesh_unicast_peer_mask(t, 0, 0));
    EXPECT_EQ(mesh_mcast_peer_mask(t, self, 0, 0, 1, 0), line_unicast_peer_mask(t, self, kRouteNorth, 1));
}

}  // namespace
}  // namespace tt::tt_fabric::saturn
