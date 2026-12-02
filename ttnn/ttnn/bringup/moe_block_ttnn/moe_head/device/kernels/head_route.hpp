// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The MoE head's one fabric route call: P1D's p1d::route (common/kernels/route_1d.hpp, P1D_PLAN.md 2.2).
//  - 2D (FABRIC_2D / a torus): routed by node - today's fabric_set_unicast_route(header, chip, mesh), multi-hop;
//  - 1D (FABRIC_1D / FABRIC_1D_RING): `hops` along the line of the connection the packet is sent on (one axis). The
//    host puts the hop count where the 2D chip id goes (head_gather_program.cpp / head_router_program.cpp: "on 1D every
//    fabric chip id field carries the hops"), so most callers pass that field as both.
// Needs the fabric headers (tt_fabric_api.h, fabric_edm_packet_header.hpp) included before it.
#pragma once

#include <cstdint>
#include "../../../common/kernels/route_1d.hpp"

namespace moe_head_route {

template <typename Header>
FORCE_INLINE void route(Header header, uint16_t chip_id, uint16_t mesh_id, uint32_t hops) {
    p1d::route(header, chip_id, mesh_id, static_cast<uint8_t>(hops));
}

}  // namespace moe_head_route
