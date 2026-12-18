// SPDX-License-Identifier: Apache-2.0
// LINE all-gather of partial sums over the 1x4 fabric line, from inside a fused program (README.md "All-reduce").
//
// One CCL core per chip; BRISC sends forward (to the ranks above), NCRISC backward (to the ranks below), each over its
// own fabric connection. Both wait until this chip's partial has landed in the core's local buffer (the producers
// signal a program semaphore), then send it as line-multicast packets (one packet reaches every chip of its
// direction): each packet is a fused write + atomic increment into a consumer core of the peers (a hub core's
// partials landing at the slot of this chip's rank, and its global semaphore). The consumer reduces (hub.hpp).
//
// Per-core runtime args (each RISC): range (chips in this direction, 0 = none), wait semaphore, wait count,
// number of packets, then per packet: source L1 address (resolve_addr), bytes, destination x, y (virtual), destination
// L1 address, destination semaphore L1 address (global semaphore); then the fabric connection args when range > 0.
#pragma once

#include "fused_common.hpp"

#if NC_DM
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#endif

namespace ncf::ccl {

#if NC_DM
constexpr uint32_t PACKET_WORDS = 6;

// NHDR packet headers used in turn (ccl_role.cpp: NCF_CCL_HDRS; other users keep 1: a flush before every packet)
template <uint32_t NHDR = 1>
FORCE_INLINE void line_send(ArgCursor pc, Tracer& tr) {
    using namespace tt::tt_fabric::linear::experimental;
    const uint32_t range = pc.next();
    const uint32_t wsem = pc.next();
    const uint32_t wcount = pc.next();
    const uint32_t npk = pc.next();
    if (range == 0) {
        return;
    }
    size_t conn_arg = pc.i + npk * PACKET_WORDS;
    tt::tt_fabric::WorkerToFabricEdmSender connection =
        tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(conn_arg);
    connection.open();
    PacketHeaderPool::reset();
    // the NoC writes into the fabric sender are flushed only before a header is reused: up to NHDR packets in flight
    volatile PACKET_HEADER_TYPE* headers[NHDR];
    for (uint32_t i = 0; i < NHDR; ++i) {
        headers[i] = PacketHeaderPool::allocate_header();
    }
    noc_semaphore_wait_min(sem_ptr(resolve_sem(wsem)), wcount);
    tr.mark(0x50);
    for (uint32_t k = 0; k < npk; ++k) {
        volatile PACKET_HEADER_TYPE* header = headers[k % NHDR];
        const uint32_t src = resolve_addr(pc.next());
        const uint32_t bytes = pc.next();
        const uint32_t x = pc.next();
        const uint32_t y = pc.next();
        const uint32_t dst = pc.next();
        const uint32_t sem = pc.next();
        if (k % NHDR == 0) {
            noc_async_writes_flushed();
        }
        fabric_multicast_noc_fused_unicast_with_atomic_inc(
            &connection,
            header,
            src,
            bytes,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(x, y, dst, 0), safe_get_noc_addr(x, y, sem, 0), 1, true},
            1,
            static_cast<uint8_t>(range));
    }
    noc_async_writes_flushed();
    connection.close();
    tr.mark(0x51);
}

// ---- entry handshake (README "Entry handshake"): cross-chip writes into a program landing.
// The core that owns a landing peers write into announces, once its program has started, that it entered: one
// line-multicast atomic increment (range = chips in this direction) into the ENTRY global semaphore of the writer
// core on every peer of that direction. Call on each RISC that holds a fabric connection (BRISC: forward ranks,
// NCRISC: backward ranks), before that RISC's first send of the program; `connection` must be open.
FORCE_INLINE void entry_announce(
    tt::tt_fabric::WorkerToFabricEdmSender& connection, volatile PACKET_HEADER_TYPE* header, uint32_t range,
    uint32_t writer_x, uint32_t writer_y, uint32_t entry_sem) {
    using namespace tt::tt_fabric::linear::experimental;
    if (range == 0) {
        return;
    }
    fabric_multicast_noc_unicast_atomic_inc(
        &connection, header,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(writer_x, writer_y, entry_sem, 0), 1, true},
        1, static_cast<uint8_t>(range));
}
#endif

#if NC_DM
// Writer side: before the first remote write of this program into the peers' landings, wait for the entries of the
// `npeers` chips it writes to, then consume them (atomic decrement: entries of a peer's next program may already be
// arriving). Call on one RISC of the writer core; other RISCs of that core wait on a local program semaphore.
FORCE_INLINE void entry_wait(uint32_t entry_sem, uint32_t npeers) {
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(entry_sem);
    noc_semaphore_wait_min(s, npeers);
    noc_semaphore_inc(get_noc_addr(entry_sem), static_cast<uint32_t>(-static_cast<int32_t>(npeers)));
    noc_async_atomic_barrier();
}
#endif

}  // namespace ncf::ccl
