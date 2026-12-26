// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Consecutive four-row exchanges with the two receive sites in collective.py.
// One connection per link stays open throughout. Each sender gathers 42
// columns locally and targets alternating helper pairs on its ring peers.
#include "api/dataflow/dataflow_api.h"
#if SENDER
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#endif

void kernel_main() {
    constexpr uint32_t payload = 42 * 2048;
    constexpr uint32_t chunk = get_compile_time_arg_val(0);
    constexpr uint32_t chunks = (payload + chunk - 1) / chunk;
    const uint32_t buffer = get_arg_val<uint32_t>(0);
    const uint32_t recv = get_arg_val<uint32_t>(1);
    const uint32_t even = get_arg_val<uint32_t>(2);
    const uint32_t odd = get_arg_val<uint32_t>(3);
    const uint32_t link = get_arg_val<uint32_t>(4);
    const uint32_t lo = get_arg_val<uint32_t>(5);
    const uint32_t hi = get_arg_val<uint32_t>(6);
    auto* local = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    auto* remote = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv);
    const auto announce = [&](uint32_t index) {
        noc_semaphore_wait(remote, 3 * chunks);
        noc_semaphore_set(remote, 0);
        const uint32_t ready = get_semaphore(index + link);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), 1);
        noc_semaphore_set_multicast(ready, get_noc_multicast_addr(lo & 255, lo >> 8, hi & 255, hi >> 8, ready), 100);
        noc_async_write_barrier();
    };
#if SENDER
#if PAIRED
    const uint32_t destinations[] = {even, get_arg_val<uint32_t>(8), odd, get_arg_val<uint32_t>(9)};
    size_t arg = 11;
#else
    size_t arg = 7;
#endif
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    PacketHeaderPool::reset();
    constexpr uint32_t depth = chunks < 4 ? chunks : 4;
    volatile PACKET_HEADER_TYPE* forward[depth];
    volatile PACKET_HEADER_TYPE* backward[depth];
    for (uint32_t h = 0; h < depth; ++h) {
        forward[h] = PacketHeaderPool::allocate_header();
        backward[h] = PacketHeaderPool::allocate_header();
    }
    fabric.open_finish();
    for (uint32_t row = 0; row < 4 * GROUPS; ++row) {
#if PAIRED
        const uint32_t xy = destinations[row % 4];
        const uint32_t source = get_arg_val<uint32_t>(7) + (row % (GROUPED_PROBE ? 4 : 2)) * payload;
#else
        const uint32_t xy = row % 2 ? odd : even;
        const uint32_t source = buffer;
#endif
        const uint64_t sem = safe_get_noc_addr(xy & 255, xy >> 8, recv, 0);
        // In the four-row schedule, row 1 uses the row 0 signal.
        // Rows 2 and 3 each require the corresponding earlier receive.
        if (!PAIRED || row % 2 == 0 || (GROUPED_PROBE && row % 4 == 3)) {
            auto* gate = (GROUPED_PROBE && row % 4 == 2)
                             ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4))
                             : local;
            noc_semaphore_wait(gate, 42);
            noc_semaphore_set(gate, 0);
        }
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t h = c % depth;
            const uint32_t size = c + 1 < chunks ? chunk : payload - c * chunk;
            const uint64_t dest = safe_get_noc_addr(xy & 255, xy >> 8, buffer + chunk * c, 0);
            const uint8_t hops = (link + c) % 2 ? 1 : 2;
            if (c >= depth) {
                noc_async_writes_flushed();
            }
            forward[h]->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
            backward[h]->to_chip_multicast(
                tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(3 - hops)});
            const auto op = tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dest, sem, 1, true};
            forward[h]->to_noc_fused_unicast_write_atomic_inc(op, size);
            backward[h]->to_noc_fused_unicast_write_atomic_inc(op, size);
            auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* header) {
                conn.wait_for_empty_write_slot();
                conn.send_payload_without_header_non_blocking_from_address(source + chunk * c, size);
                conn.send_payload_flush_non_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));
            };
            send(fabric.get_forward_connection(), forward[h]);
            send(fabric.get_backward_connection(), backward[h]);
        }
        noc_async_writes_flushed();
#if PAIRED
        // Each receiver announces arrival only after its local payload
        // has been sent. This protects both the source and ready slots.
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(6)), 1);
#else
        if (row % 2) {
            noc_semaphore_inc(get_noc_addr(odd & 255, odd >> 8, get_semaphore(6)), 1);
        } else {
            announce(7);
        }
#endif
    }
    fabric.close();
#else
    for (uint32_t i = 0; i < (PAIRED ? 1 : 2) * GROUPS; ++i) {
        // Wait for local send completion as well as the three remote
        // payloads before letting the workers reuse the outgoing slot.
        noc_semaphore_wait(local, 1);
        noc_semaphore_set(local, 0);
#if PAIRED
        announce(get_arg_val<uint32_t>(10) < 4 ? 7 : 2);
#else
        announce(2);
#endif
    }
#endif
}
