// SPDX-License-Identifier: Apache-2.0
#include "noc.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

// Q goes to the group leader for a user. Its result goes directly into
// the local four-head slice in each rank's mixed activation on the boundary.
void kernel_main() {
    using namespace dsa;
    constexpr auto owned = get_compile_time_arg_val(0) / 4;
    static_assert(owned == 1 || owned == 2 || owned == 4);
    const auto rank = get_arg_val<uint32_t>(0);
    const auto entry = get_arg_val<uint32_t>(1);
    const auto sender = get_arg_val<uint32_t>(2);
    const auto bx = get_arg_val<uint32_t>(67);
    const auto q = get_arg_val<uint32_t>(68);
#if NEMO_BATCH_RETURN & 4
    static_assert(owned == 4 && GROUPS == 4);
    size_t arg = 86;  // 16 projection row destinations after the original arguments
#else
    const auto y = get_arg_val<uint32_t>(69);
    size_t arg = 70;
#endif
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    PacketHeaderPool::reset();
    auto fwd = PacketHeaderPool::allocate_header();
    auto bwd = PacketHeaderPool::allocate_header();
    cb_reserve_back(TP_BUFFER, 1);
    const auto base = get_write_ptr(TP_BUFFER);
    for (uint32_t i = 0; i < 64; ++i) {
        noc_semaphore_inc(at(peer(i), get_semaphore(TP_RANK)), rank + 1);
    }
    noc_async_atomic_barrier();
    fabric.open_finish();
    // No rank can target a program-local mailbox until all receive grids
    // have started. The entry semaphore has a persistent allocation.
    const auto ack = safe_get_noc_addr(sender >> 16, sender & 65535, entry, 0);
    auto arrive = [&](auto& conn, volatile PACKET_HEADER_TYPE* hdr, uint8_t hops) {
        hdr->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
        hdr->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{ack, 1});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
    };
    arrive(fabric.get_forward_connection(), fwd, 2);
    arrive(fabric.get_backward_connection(), bwd, 1);
    noc_async_writes_flushed();
    noc_semaphore_wait(words(entry), 3);
    noc_semaphore_set(words(entry), 0);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        // One launch notification and 16 result writers per local user.
        wait_for(TP_READY, 1 + 16 * owned * pass);
#if NEMO_BATCH_RETURN & 4
        // Identical mailbox and semaphore IDs on the projection workers.
        // Each receiver returns two credits to the boundary after its writes.
        const auto sem = get_semaphore(TP_ARRIVED);
        constexpr uint8_t credits = 1;
#else
        const auto sem = get_semaphore(pass ? 4 : TP_ARRIVED);
        // The unchanged boundary waits for eight credits per worker group.
        const uint8_t credits = pass ? (8 * GROUPS) / (4 * owned) : 1;
#endif
        for (uint32_t g = 0; g < owned; ++g) {
            const auto leader = peer((g % GROUPS) * N + g / GROUPS);
#if NEMO_BATCH_RETURN & 2
            static_assert(owned == 4 && GROUPS == 4);
            if (pass && !(g & 1)) {
                // All four group leaders have signalled completion. Two
                // complete rows of 16 heads fill the 16 KiB sender buffer.
                for (uint32_t i = 0; i < 2; ++i) {
                    noc_async_read(at(peer((g + i) * N), base + 8192), base + 8192 * i, 8192);
                }
                noc_async_read_barrier();
            }
#endif
#if NEMO_BATCH_RETURN & 4
            const auto xy = pass ? get_arg_val<uint32_t>(70 + rank * owned + g) : leader;
            const auto dst = pass ? get_write_ptr(18) : base + 2048 * rank;
#else
            const auto xy = pass ? bx : leader;
            const auto dst = pass ? y + 2048 * (rank * owned + g) : base + 2048 * rank;
#endif
            const auto packet = safe_get_noc_addr(xy >> 16, xy & 65535, dst, 0);
            const auto done = safe_get_noc_addr(xy >> 16, xy & 65535, sem, 0);
            for (uint32_t step = 0; step < 4; ++step) {
                const auto target = (rank + step) % 4;
#if NEMO_BATCH_RETURN & 2
                const auto payload = pass ? base + 8192 * (g & 1) + 2048 * target : base;
                if (!pass) {
                    noc_async_read(at(bx, q + (target * owned + g) * 4608), base, 2048);
                    noc_async_read_barrier();
                }
#else
                const auto src =
                    pass ? at(leader, base + 8192 + target * 2048) : at(bx, q + (target * owned + g) * 4608);
                noc_async_read(src, base, 2048);
                noc_async_read_barrier();
#endif
                if (!step) {
#if NEMO_BATCH_RETURN & 2
                    noc_async_write(payload, at(xy, dst), 2048);
#else
                    noc_async_write(base, at(xy, dst), 2048);
#endif
                    noc_async_write_barrier();
                    noc_semaphore_inc(at(xy, sem), credits);
                    noc_async_atomic_barrier();
                    continue;
                }
                auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* hdr, uint8_t hops) {
                    hdr->to_chip_unicast(hops);
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{packet, done, credits, true}, 2048);
                    conn.wait_for_empty_write_slot();
#if NEMO_BATCH_RETURN & 2
                    conn.send_payload_without_header_non_blocking_from_address(payload, 2048);
#else
                    conn.send_payload_without_header_non_blocking_from_address(base, 2048);
#endif
                    conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
                };
                if (step == 1 || (step == 2 && !(g & 1))) {
                    send(fabric.get_forward_connection(), fwd, step);
                } else {
                    send(fabric.get_backward_connection(), bwd, 4 - step);
                }
                noc_async_writes_flushed();
            }
        }
    }
    fabric.close();
}
