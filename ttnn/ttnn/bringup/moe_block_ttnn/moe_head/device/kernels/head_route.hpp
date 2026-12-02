// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The MoE head's one fabric route call (P1D_PLAN.md 2.2 p1d_route; the same pattern as moe_tail's all-to-all
// port_fabric_sender.cpp route_to). Every head sender routes through it:
//  - 2D (FABRIC_2D / a torus): routed by node - today's fabric_set_unicast_route(header, chip, mesh), multi-hop;
//  - 1D (FABRIC_1D / FABRIC_1D_RING): `hops` along the line of the connection the packet is sent on. A 1D packet only
//    ever travels one axis: the host puts the hop count where the 2D chip id goes (head_gather_program.cpp,
//    head_router_program.cpp: "on 1D every fabric chip id field carries the hops"), so callers pass that field as both.
// Needs the fabric headers (tt_fabric_api.h, fabric_edm_packet_header.hpp) included before it.
#pragma once

#include <cstdint>

#if defined(ROUTING_MODE)
#include "tt_metal/fabric/hw/inc/fabric_routing_mode.h"
#endif

namespace moe_head_route {

#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
inline constexpr bool kFabric2D = true;
#else
inline constexpr bool kFabric2D = false;
#endif

template <typename Header>
FORCE_INLINE void route(Header header, uint16_t chip_id, uint16_t mesh_id, uint32_t hops) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    (void)hops;
    (void)fabric_set_unicast_route(header, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::LowLatencyPacketHeader*>(header),
        static_cast<uint16_t>(hops));
#endif
}

}  // namespace moe_head_route
