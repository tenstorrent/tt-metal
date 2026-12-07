// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Platform probe (tools/probe_fabric.py): fabric ping-pong between two chips of the 1x4 mesh. BRISC of one core per
// chip. Role 0 (initiator) sends a fused write(len bytes) + atomic-inc packet `dist` hops along its connection's
// direction (as a multicast of range `dist`: the AR's packet kind), then waits for the reply; role 1 (responder)
// waits, then replies `dist` hops back. 1D (LowLatencyPacketHeader) or 2D (HybridMeshPacketHeader) fabric. Round trip =
// (t_end - t_start) / iters. Role 2: idle. Sync words (16 B each) in a persistent L1 buffer: 0 = arrival counter,
// 1/2 = start/end timestamps (lo), 3 = iterations done.
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

template <class H>
inline void set_route(volatile tt_l1_ptr H* h, uint32_t rng, uint32_t anchor, uint32_t mesh_id, uint32_t dir) {
    if constexpr (std::is_same_v<H, tt::tt_fabric::HybridMeshPacketHeader>) {
        uint16_t e[4] = {0, 0, 0, 0};
        e[dir] = rng;
        fabric_set_mcast_route(h, anchor, mesh_id, e[0], e[1], e[2], e[3]);
    } else {
        h->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(rng)});
    }
}

void kernel_main() {
    using namespace tt::tt_fabric;
    size_t a = 0;
    const uint32_t sync = get_arg_val<uint32_t>(a++);
    const uint32_t buf = get_arg_val<uint32_t>(a++);
    const uint32_t role = get_arg_val<uint32_t>(a++);
    const uint32_t rng = get_arg_val<uint32_t>(a++);     // multicast range (hops) along the connection's direction
    const uint32_t anchor = get_arg_val<uint32_t>(a++);  // 2D: first-hop chip id
    const uint32_t mesh_id = get_arg_val<uint32_t>(a++);
    const uint32_t dir = get_arg_val<uint32_t>(a++);  // 2D: eth direction of the first hop (0 E, 1 W, 2 N, 3 S)
    const uint32_t cx = get_arg_val<uint32_t>(a++);
    const uint32_t cy = get_arg_val<uint32_t>(a++);
    const uint32_t len = get_arg_val<uint32_t>(a++);
    const uint32_t iters = get_arg_val<uint32_t>(a++);
    if (role == 2) {
        return;
    }
    auto w = [&](uint32_t i) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + 16 * i); };
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    conn.open();
    using Hdr = PACKET_HEADER_TYPE;
    auto* h = PacketHeaderPool::allocate_header();
    set_route(h, rng, anchor, mesh_id, dir);
    h->to_noc_fused_unicast_write_atomic_inc(
        NocUnicastAtomicIncFusedCommandHeader{
            safe_get_noc_addr(cx, cy, buf, 0), safe_get_noc_addr(cx, cy, sync, 0), 1, true},
        len);
    auto send = [&]() {
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(buf, len);
        conn.send_payload_flush_non_blocking_from_address((uint32_t)h, sizeof(Hdr));
    };
    auto wait = [&](uint32_t v) {
        do {
            invalidate_l1_cache();
        } while (static_cast<int32_t>(*w(0) - v) < 0);
    };
    const uint32_t base = *w(0);
    const uint64_t t0 = get_timestamp();
    for (uint32_t i = 1; i <= iters; i++) {
        if (role == 0) {
            send();
            wait(base + i);
        } else {
            wait(base + i);
            send();
        }
        noc_async_writes_flushed();
    }
    const uint64_t t1 = get_timestamp();
    *w(1) = static_cast<uint32_t>(t0);
    *w(2) = static_cast<uint32_t>(t1);
    *w(3) = iters;
    conn.close();
    noc_async_full_barrier();
}
