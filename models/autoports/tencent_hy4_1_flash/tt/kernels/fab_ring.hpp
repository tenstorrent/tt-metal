// SPDX-License-Identifier: Apache-2.0
//
// Fabric sends on the 1x4 ring (FABRIC_1D_RING, direct links between neighbours, 2 links per hop) from one worker core:
// one persistent connection to the right and one to the left neighbour on this core's link. A packet multicast with
// range r lands at the SAME L1 address and core on the next r chips of that direction, then bumps a counter there.
#pragma once
#include <cstddef>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace fr {
using Hdr = tt::tt_fabric::LowLatencyPacketHeader;
constexpr uint32_t NHDR = 2;
struct Dir {
    tt::tt_fabric::WorkerToFabricEdmSender conn;
    volatile tt_l1_ptr Hdr* h[NHDR];
    uint32_t next = 0;
    void open(size_t& a) {
        conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        conn.open();
        for (uint32_t i = 0; i < NHDR; i++) {
            h[i] = reinterpret_cast<volatile tt_l1_ptr Hdr*>(PacketHeaderPool::allocate_header());
        }
    }
    // write `len` bytes at src to (x, y, dst) on the next `range` chips (start = first hop), then +1 on (x, y, cnt)
    FORCE_INLINE void send(uint32_t src, uint32_t len, uint32_t x, uint32_t y, uint32_t dst, uint32_t cnt, uint32_t range, uint32_t start = 1, bool signal = true) {
        if (next == NHDR) {
            noc_async_writes_flushed();  // the headers' previous packets have left L1
            next = 0;
        }
        volatile tt_l1_ptr Hdr* p = h[next++];
        p->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{(uint8_t)start, (uint8_t)range});
        if (signal) {
            p->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    safe_get_noc_addr(x, y, dst, 0), safe_get_noc_addr(x, y, cnt, 0), 1, true},
                len);
        } else {
            p->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{safe_get_noc_addr(x, y, dst, 0)}, len);
        }
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(src, len);
        conn.send_payload_flush_non_blocking_from_address((uint32_t)p, sizeof(Hdr));
    }
    void close() {
        while (conn.get_num_free_write_slots() != conn.num_buffers_per_channel) {}
        conn.close();
    }
};
// one packet to all three peers: two hops one way, one hop the other; the longer way first
FORCE_INLINE void to_all(Dir& r, Dir& l, uint32_t src, uint32_t len, uint32_t x, uint32_t y, uint32_t cnt, bool right2, bool signal = true) {
    (right2 ? r : l).send(src, len, x, y, src, cnt, 2, 1, signal);
    (right2 ? l : r).send(src, len, x, y, src, cnt, 1, 1, signal);
}
inline volatile tt_l1_ptr uint32_t* W(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline void wait_ge(uint32_t a, uint32_t v) {
    do {
        invalidate_l1_cache();
    } while ((int32_t)(*W(a) - v) < 0);
}
}  // namespace fr
