// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// P1D (relpf/P1D_PLAN.md section 2.1): the MoE block on a 1D fabric (FABRIC_1D lines, FABRIC_1D_RING rings). A 1D
// fabric routes a packet along ONE line (a mesh row or column) by hop count; it cannot turn. Plan1D gives every pair of
// chips its route as one leg (same row / column) or two legs through a turn chip, where the sender's op relays it (the
// relay contract, P1D_PLAN 2.3). On a 2D fabric nothing here is used: FirstHops stay the fabric's own (bit-identical).

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_types.hpp>

#include "mesh_routing.hpp"

namespace ttnn::operations::bringup::moe_block {

enum class FabricKind : uint8_t { Mesh2D = 0, Line1D = 1, Ring1D = 2 };
FabricKind fabric_kind(tt::tt_fabric::FabricConfig cfg);  // 2D / torus -> Mesh2D; FABRIC_1D -> Line1D; _RING -> Ring1D
inline bool is_1d(FabricKind k) { return k != FabricKind::Mesh2D; }
// (torus X, torus Y) the mesh plan uses for a fabric config: the 2D torus axes, both axes for FABRIC_1D_RING, none for
// FABRIC_1D lines.
std::pair<bool, bool> fabric_wraps(tt::tt_fabric::FabricConfig cfg);

struct Leg {
    Dir dir = Dir::XPlus;
    uint8_t hops = 0;  // >= 1 on a real leg
    bool operator==(const Leg&) const = default;
};
// n = 0: src == dst; 1: same row / column, legs[0] only; 2: legs[0] to `turn`, then legs[1] from `turn`.
struct Route {
    uint8_t n = 0;
    std::array<Leg, 2> legs{};
    ChipCoord turn{};
    bool operator==(const Route&) const = default;
};

// Every pair's route on topo (block coordinates). Per axis the direction is the shorter way round a ring (tie: +, as
// combine_rf.sparse_combine_l1.route), on a line the only way. x_first: a 2-leg route goes along the source's row (X)
// first, then the destination's column (Y); else Y first. Host-only (no device): the mesh plan has already checked
// that every block-coordinate neighbour is a direct link (mesh_plan throws otherwise), which is all a 1D route uses.
struct Plan1D {
    MeshTopology topo;
    bool x_first = true;
    Route route(ChipCoord s, ChipCoord t) const;
    Route route(uint32_t s, uint32_t t) const { return route(topo.coord(s), topo.coord(t)); }
    // one word per destination for a kernel: dir0 | hops0 << 2 | dir1 << 8 | hops1 << 10 | turn index << 16 | n << 24
    std::vector<uint32_t> packed_row(uint32_t src) const;
    // the first leg's direction of every pair, in FirstHops form (the ports a sender leaves by on 1D)
    FirstHops first_hops() const;
    bool operator==(const Plan1D&) const = default;
};
inline constexpr uint32_t kRoute1DWordsPerDst = 1;
uint32_t pack_route(const Route& r, const MeshTopology& topo);
Route unpack_route(uint32_t w, const MeshTopology& topo);

Plan1D plan_1d(const MeshTopology& topo, bool x_first = true);

}  // namespace ttnn::operations::bringup::moe_block
