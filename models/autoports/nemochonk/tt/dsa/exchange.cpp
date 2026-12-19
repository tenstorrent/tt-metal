// SPDX-License-Identifier: Apache-2.0
#include "noc.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

// B1 sends 16 shortlists of 128 ordered key and position pairs. B16
// sends 64 lists of 128 selected IDs for the local four queries.
void kernel_main() {
    using namespace dsa;
    const auto rank = get_arg_val<uint32_t>(0);
    const auto entry = get_arg_val<uint32_t>(1);
    const auto sender = get_arg_val<uint32_t>(2);
    size_t arg = 3 + N;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    PacketHeaderPool::reset();
    auto fwd = PacketHeaderPool::allocate_header();
    auto bwd = PacketHeaderPool::allocate_header();
    cb_reserve_back(TP_BUFFER, 1);
    const auto buf = get_write_ptr(TP_BUFFER);
    for (uint32_t i = 0; i < N; ++i) {
        noc_semaphore_inc(at(peer(i), get_semaphore(TP_RANK)), rank + 1);
    }
    noc_async_atomic_barrier();
    fabric.open_finish();
    const auto ready = words(get_semaphore(TP_READY));
    noc_semaphore_wait_min(ready, N);
    if (ready[0] == N) {
        // Entry synchronizes globally allocated semaphores before the
        // first write into remote program-local memory.
#ifdef OWNER_INDEX
        constexpr uint32_t bytes = 512;
        const auto dst = buf + rank * bytes;
#else
        constexpr uint32_t bytes = 1024;
        const auto dst = buf + 1024;
#endif
        auto src = buf + 2048;
        auto broadcast = [&](uint32_t xy, bool data) {
            const auto packet = safe_get_noc_addr(xy >> 16, xy & 65535, dst, 0);
            const auto ack = safe_get_noc_addr(xy >> 16, xy & 65535, data ? get_semaphore(TP_ARRIVED) : entry, 0);
            auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* hdr, uint8_t hops) {
                hdr->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
                if (data) {
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{packet, ack, 1, true}, bytes);
                } else {
                    hdr->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{ack, 1});
                }
                conn.wait_for_empty_write_slot();
                if (data) {
                    conn.send_payload_without_header_non_blocking_from_address(src, bytes);
                }
                conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
            };
            send(fabric.get_forward_connection(), fwd, 2);
            send(fabric.get_backward_connection(), bwd, 1);
            noc_async_writes_flushed();
        };
        broadcast(sender, false);
        noc_semaphore_wait(words(entry), 3);
        noc_semaphore_set(words(entry), 0);
#ifdef OWNER_INDEX
        // Every local worker owns 128 selected positions for one user.
        // Place the packet in the worker's corresponding remote wave.
        for (uint32_t i = 0; i < N; ++i) {
            const auto target = peer(i);
            noc_async_read(at(target, dst), src, bytes);
            noc_async_read_barrier();
            broadcast(target, true);
        }
#else
#if NEMO_TP_PACKETS == 2
        // Each packet occupies a distinct, immutable sender slot.
        // Issue all local writes, then release their targets together.
        for (uint32_t i = 0; i < 16; ++i) {
            noc_async_write(src + i * bytes, at(peer(16 * rank + i), dst), bytes);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < 16; ++i) {
            signal(peer(16 * rank + i), TP_ARRIVED);
        }
#endif
        for (uint32_t i = 0; i < 16; ++i) {
            const auto target = peer(16 * rank + i);
#ifdef NEMO_TP_PACKETS
            src = buf + 2048 + i * bytes;
#else
            for (uint32_t j = 0; j < 4; ++j) {
                noc_async_read(at(peer(4 * i + j), buf), src + 256 * j, 256);
            }
            noc_async_read_barrier();
#endif
#if NEMO_TP_PACKETS != 2
            noc_async_write(src, at(target, dst), 1024);
#endif
            broadcast(target, true);
#if NEMO_TP_PACKETS != 2
            noc_async_write_barrier();
            signal(target, TP_ARRIVED);
#endif
        }
        noc_async_atomic_barrier();
#endif
    }
    fabric.close();
}
