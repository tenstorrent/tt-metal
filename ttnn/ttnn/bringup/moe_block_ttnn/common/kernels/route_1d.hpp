// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// P1D (relpf/P1D_PLAN.md section 2.2): the one routing call of every MoE block sender, for both routing modes.
//  - 2D fabric (ROUTING_MODE_2D): routed by node, as before (bit-identical code path).
//  - 1D fabric (FABRIC_1D / FABRIC_1D_RING): a packet travels `hops` along the line of the connection it is sent on and
//    can not turn; it must carry exactly one leg of the host's Plan1D route (mesh_routing_1d.hpp), sent on the
//    connection of that leg's direction. A 2-leg delivery lands in the turn chip's relay (P1D_PLAN 2.3).
// The host passes both the node (chip, mesh) and the leg's hops as runtime args, so one kernel serves both fabrics.
// Include after the fabric headers (tt_fabric_api.h, fabric_edm_packet_header.hpp).

#pragma once

#include <cstdint>

#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
#define P1D_FABRIC_IS_1D 0
#else
#define P1D_FABRIC_IS_1D 1
#endif

namespace p1d {

inline constexpr bool fabric_is_1d = P1D_FABRIC_IS_1D != 0;

// a Plan1D packed route word (Plan1D::packed_row): dir0 | hops0 << 2 | dir1 << 8 | hops1 << 10 | turn << 16 | n << 24
struct RouteWord {
    uint32_t w;
    uint32_t dir0() const { return w & 3u; }
    uint32_t hops0() const { return (w >> 2) & 0x3Fu; }
    uint32_t dir1() const { return (w >> 8) & 3u; }
    uint32_t hops1() const { return (w >> 10) & 0x3Fu; }
    uint32_t turn() const { return (w >> 16) & 0xFFu; }
    uint32_t legs() const { return (w >> 24) & 0xFFu; }
};

template <typename Header>
FORCE_INLINE void route(volatile tt_l1_ptr Header* h, uint16_t dst_chip, uint16_t dst_mesh, uint8_t hops) {
#if P1D_FABRIC_IS_1D
    (void)dst_chip;
    (void)dst_mesh;
    (void)tt::tt_fabric::fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::LowLatencyPacketHeader*>(h), static_cast<uint16_t>(hops));
#else
    (void)hops;
    (void)tt::tt_fabric::fabric_set_unicast_route(h, dst_chip, dst_mesh);
#endif
}

}  // namespace p1d
