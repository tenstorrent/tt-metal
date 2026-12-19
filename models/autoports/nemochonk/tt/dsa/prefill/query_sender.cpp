// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "common.hpp"
#ifdef DSA_DRAIN
#include "overlay/publish.hpp"
#endif

// A worker owns LOCAL_ROWS full queries. During selection, push the other
// ranks' four heads directly into its L1 inbox. Once the complete layer of
// attention finishes, reverse those routes to return the four-head results.
void kernel_main() {
    using namespace pf;
    static_assert(ALL_HEADS && RANKS == 4 && EPOCH == TOKENS);
#ifdef DENSE_GROUPS
    // Worker zero makes the same dynamic decision on every rank.
    auto mode = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait_min(mode, 1);
#ifndef DSA_DRAIN
    if (*mode == 2) {
        return;
    }
#endif
#endif
    const auto rank = get_arg_val<uint32_t>(0);
    const auto entry = get_arg_val<uint32_t>(1);
    const auto sender = get_arg_val<uint32_t>(2);
    const auto x = TensorAccessor(TensorAccessorArgs<11>(), get_arg_val<uint32_t>(3 + WORKERS), 4608);
    size_t arg = 4 + WORKERS;
#ifdef DSA_DRAIN
    const auto partial = TensorAccessor(TensorAccessorArgs<DSA_DRAIN>(), get_arg_val<uint32_t>(4 + WORKERS), 6144);
    ++arg;
#endif
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    PacketHeaderPool::reset();
    auto fwd = PacketHeaderPool::allocate_header();
    auto bwd = PacketHeaderPool::allocate_header();
    cb_reserve_back(IDS, ID_PAGES);
    const uint32_t base = get_write_ptr(IDS);
    fabric.open_finish();
    auto sem = [](uint32_t address) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address); };
    auto barrier = [&](uint32_t address, uint32_t expected) {
        const auto ack = safe_get_noc_addr(sender >> 16, sender & 65535, address, 0);
        auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* hdr, uint8_t hops) {
            hdr->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
            hdr->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{ack, 1});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
        };
        send(fabric.get_forward_connection(), fwd, 2);
        send(fabric.get_backward_connection(), bwd, 1);
        noc_async_writes_flushed();
        noc_semaphore_wait_min(sem(address), expected);
    };
#ifdef NEMO_DSA_LINK
    // Sender assignment follows physical worker parity. With six
    // shards only the first four own output rows. Skipping the two
    // scoring workers preserves parity across group boundaries.
    static_assert((QUERIES == SHARDS && SHARDS == 4 && OWNERS == 96) || (QUERIES == 8 && SHARDS == 6 && OWNERS == 64));
    static_assert(OWNER_SHARDS % 2 == 0 && SHARDS % 2 == 0);
    constexpr uint32_t links = 2, lane = NEMO_DSA_LINK;
#else
    constexpr uint32_t links = 1, lane = 0;
#endif
    constexpr uint32_t owned = OWNERS / links;
#ifdef DSA_DRAIN
    static_assert(links == 2 && TOKENS == 512);
    auto drain = [&]() { side::publish<lane>(rank, sender, partial, fabric, fwd, bwd, barrier); };
#ifdef DENSE_GROUPS
    if (*mode == 2) {
        // Dense attention skips both Q and heads. Still fence program
        // entry on all ranks before a heartbeat can reach local sem 1.
        barrier(entry, 3);
        noc_semaphore_set(sem(entry), 0);
        drain();
        fabric.close();
        return;
    }
#endif
#endif
    uint32_t seen = 0;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        if (pass) {
            noc_semaphore_wait(sem(get_semaphore(READY)), owned);
        }
        // Also fences the reuse of all Q inboxes for the returned heads.
        barrier(entry, 3);
        noc_semaphore_set(sem(entry), 0);
        for (uint32_t j = 0; j < owned; ++j) {
            const auto i = owner_worker(j * links + lane);
            const auto xy = get_arg_val<uint32_t>(3 + i);
            const auto ack = safe_get_noc_addr(xy >> 16, xy & 65535, get_semaphore(DELIVERED), 0);
            for (uint32_t r = 0; r < LOCAL_ROWS; ++r) {
                const auto dst = safe_get_noc_addr(xy >> 16, xy & 65535, inbox(base, r, rank), 0);
                for (uint32_t step = 1; step <= 3; ++step) {
                    const uint32_t target = (rank + step) % 4;
                    const auto src = pass ? get_noc_addr(xy >> 16, xy & 65535, heads(base, r, target))
                                          : x.get_noc_addr(query_row(group_start(0, i), i, r, target));
                    noc_async_read(src, base, 2048);
                    noc_async_read_barrier();
                    auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* hdr, uint8_t hops) {
                        hdr->to_chip_unicast(hops);
                        hdr->to_noc_fused_unicast_write_atomic_inc(
                            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, ack, 1, true}, 2048);
                        conn.wait_for_empty_write_slot();
                        conn.send_payload_without_header_non_blocking_from_address(base, 2048);
                        conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
                    };
                    // Split the opposite chip's traffic across both paths.
                    if (step == 1 || (step == 2 && !(j & 1))) {
                        send(fabric.get_forward_connection(), fwd, step);
                    } else {
                        send(fabric.get_backward_connection(), bwd, 4 - step);
                    }
                    noc_async_writes_flushed();
                }
            }
            if ((j + 1) % (16 / LOCAL_ROWS) == 0 && j + 1 < owned) {
                seen += 3;
                barrier(get_semaphore(4), seen);
            }
        }
#ifdef DSA_DRAIN
        if (!pass) {
            drain();
        }
#endif
    }
    fabric.close();
}
