// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "mesh_routing_1d.hpp"

#include <tt_stl/assert.hpp>

namespace ttnn::operations::bringup::moe_block {

FabricKind fabric_kind(tt::tt_fabric::FabricConfig cfg) {
    using FC = tt::tt_fabric::FabricConfig;
    switch (cfg) {
        case FC::FABRIC_1D: return FabricKind::Line1D;
        case FC::FABRIC_1D_RING: return FabricKind::Ring1D;
        default: return FabricKind::Mesh2D;
    }
}

std::pair<bool, bool> fabric_wraps(tt::tt_fabric::FabricConfig cfg) {
    using FC = tt::tt_fabric::FabricConfig;
    switch (cfg) {
        case FC::FABRIC_1D_RING: return {true, true};
        case FC::FABRIC_2D_TORUS_XY: return {true, true};
        case FC::FABRIC_2D_TORUS_X: return {true, false};
        case FC::FABRIC_2D_TORUS_Y: return {false, true};
        default: return {false, false};
    }
}

namespace {

// (sign, hops) from a to b on an n-line or n-ring; a ring takes the shorter way, a tie goes + (combine_rf route()).
std::pair<int, uint32_t> step(uint32_t n, uint32_t a, uint32_t b, bool wrap) {
    if (a == b) {
        return {0, 0};
    }
    if (wrap) {
        const uint32_t f = (b + n - a) % n;
        const bool plus = 2 * f <= n;
        return {plus ? 1 : -1, plus ? f : n - f};
    }
    return {b > a ? 1 : -1, b > a ? b - a : a - b};
}

}  // namespace

Route Plan1D::route(ChipCoord s, ChipCoord t) const {
    TT_FATAL(s.r < topo.R && s.c < topo.C && t.r < topo.R && t.c < topo.C, "Plan1D: chip outside the mesh");
    Route out;
    if (s == t) {
        return out;
    }
    const auto [sx, hx] = step(topo.C, s.c, t.c, topo.wrap_x);
    const auto [sy, hy] = step(topo.R, s.r, t.r, topo.wrap_y);
    const Leg lx{sx > 0 ? Dir::XPlus : Dir::XMinus, static_cast<uint8_t>(hx)};
    const Leg ly{sy > 0 ? Dir::YPlus : Dir::YMinus, static_cast<uint8_t>(hy)};
    if (hy == 0) {
        out.n = 1;
        out.legs[0] = lx;
        out.turn = t;
    } else if (hx == 0) {
        out.n = 1;
        out.legs[0] = ly;
        out.turn = t;
    } else {
        out.n = 2;
        out.legs[0] = x_first ? lx : ly;
        out.legs[1] = x_first ? ly : lx;
        out.turn = x_first ? ChipCoord{s.r, t.c} : ChipCoord{t.r, s.c};
    }
    return out;
}

uint32_t pack_route(const Route& r, const MeshTopology& topo) {
    return uint32_t(r.legs[0].dir) | uint32_t(r.legs[0].hops) << 2 | uint32_t(r.legs[1].dir) << 8 |
           uint32_t(r.legs[1].hops) << 10 | topo.index(r.turn) << 16 | uint32_t(r.n) << 24;
}

Route unpack_route(uint32_t w, const MeshTopology& topo) {
    Route r;
    r.legs[0] = {static_cast<Dir>(w & 3u), static_cast<uint8_t>((w >> 2) & 0x3Fu)};
    r.legs[1] = {static_cast<Dir>((w >> 8) & 3u), static_cast<uint8_t>((w >> 10) & 0x3Fu)};
    r.turn = topo.coord((w >> 16) & 0xFFu);
    r.n = static_cast<uint8_t>((w >> 24) & 0xFFu);
    return r;
}

std::vector<uint32_t> Plan1D::packed_row(uint32_t src) const {
    const uint32_t N = topo.num_chips();
    std::vector<uint32_t> out(N, 0);
    for (uint32_t t = 0; t < N; ++t) {
        out[t] = pack_route(route(src, t), topo);
    }
    return out;
}

FirstHops Plan1D::first_hops() const {
    const uint32_t N = topo.num_chips();
    FirstHops fh{.N = N, .dirs = std::vector<uint8_t>(static_cast<size_t>(N) * N, 0)};
    for (uint32_t s = 0; s < N; ++s) {
        for (uint32_t t = 0; t < N; ++t) {
            if (s != t) {
                fh.dirs[static_cast<size_t>(s) * N + t] = static_cast<uint8_t>(route(s, t).legs[0].dir);
            }
        }
    }
    return fh;
}

Plan1D plan_1d(const MeshTopology& topo, bool x_first) {
    TT_FATAL(topo.num_chips() <= 256, "Plan1D: at most 256 chips (the packed turn index), got {}", topo.num_chips());
    TT_FATAL(topo.R <= 63 && topo.C <= 63, "Plan1D: an axis of at most 63 chips (6-bit hops)");
    return Plan1D{.topo = topo, .x_first = x_first};
}

}  // namespace ttnn::operations::bringup::moe_block
