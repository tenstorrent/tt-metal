// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace side {
// Each link writes its own sender core on all four chips. Fused remote
// write+increment targets the same L1 as its counter. Use no fabric
// resources beyond those already open for Q and the returned heads.
template <uint32_t Lane, typename Partial, typename Fabric, typename Header, typename Barrier>
static __attribute__((noinline)) void publish(
    uint32_t rank, uint32_t xy, const Partial& partial, Fabric& fabric, Header fwd, Header bwd, Barrier barrier) {
    const uint32_t counters = get_write_ptr(53);
    const uint32_t ring = get_write_ptr(14);
    auto sem = [](uint32_t address) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address); };
    for (uint32_t j = 0; j < 16; ++j) {
        noc_semaphore_set(sem(counters + j * 64), 0);
    }
    noc_semaphore_set(sem(get_semaphore(5)), 1);
    for (uint32_t group = 0; group < 32; ++group) {
        // Two 8-row halves. The global handshake after local retirement
        // protects the next reuse. Separate parity counters prevent a
        // later heartbeat from counting toward a straggler's barrier.
        if (group >= 2) {
            noc_semaphore_wait_min(sem(get_semaphore(7)), (group - 1) * 8);
        }
        barrier(get_semaphore(group % 2 ? 6 : 1), 3 * (group / 2 + 1));
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t t = group * 8 + j;
            const uint32_t slot = ring + (4 * (t % 16) + rank) * 6144;
            const uint32_t arrival = counters + (t % 16) * 64;
            noc_async_read(partial.get_noc_addr(Lane + 2 * t), slot, 6144);
            noc_async_read_barrier();
            // The 1-D ring defaults to 4352 B max payload. As in the
            // ordinary exit, each fragment atomically signals completion.
            for (uint32_t offset = 0; offset < 6144; offset += 4096) {
                const uint32_t bytes = offset ? 2048 : 4096;
                const auto dst = safe_get_noc_addr(xy >> 16, xy & 65535, slot + offset, 0);
                const auto ack = safe_get_noc_addr(xy >> 16, xy & 65535, arrival, 0);
                auto send = [&](auto& conn, Header hdr, uint8_t hops) {
                    hdr->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, ack, 1, true}, bytes);
                    conn.wait_for_empty_write_slot();
                    conn.send_payload_without_header_non_blocking_from_address(slot + offset, bytes);
                    conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
                };
                send(fabric.get_forward_connection(), fwd, 1 + (t % 2 == 0));
                send(fabric.get_backward_connection(), bwd, 1 + (t % 2 != 0));
                noc_async_writes_flushed();
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, arrival), 1);
        }
        noc_async_atomic_barrier();
    }
    noc_semaphore_wait_min(sem(get_semaphore(7)), 256);
}
}  // namespace side
