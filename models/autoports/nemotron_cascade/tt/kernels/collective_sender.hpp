// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Adapted from gpt_oss/tt/fused_decode/kernels/boundary_sender.cpp.
// One helper and Ethernet link per half of the hidden vector. Launch alongside
// the layer, so connection opening and header construction overlap its compute.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
#ifdef TP_FP32
    constexpr uint32_t payload = 42 * 128 * BATCH_SIZE;
#ifdef TP_TINY
    static_assert(!TP_DUAL && BATCH_SIZE <= 2 && payload * 4 <= 172032);
#ifdef TP_SPLIT_RX
#error "Tiny payloads have one receive counter per link"
#endif
#else
    static_assert(TP_SPLIT_RX && !TP_DUAL);
#endif
#else
    constexpr uint32_t payload = 42 * 64 * BATCH_SIZE;
#endif
    constexpr uint32_t chunk = get_compile_time_arg_val(0);
    constexpr uint32_t chunks = (payload + chunk - 1) / chunk;
    const uint32_t buffer = get_arg_val<uint32_t>(0);
    const uint32_t recv = get_arg_val<uint32_t>(1);
    const uint32_t x = get_arg_val<uint32_t>(2);
    const uint32_t y = get_arg_val<uint32_t>(3);
    const uint32_t link = get_arg_val<uint32_t>(4);
    const uint32_t lo = get_arg_val<uint32_t>(5);
    const uint32_t hi = get_arg_val<uint32_t>(6);
    size_t arg = 7;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);

    // Split the two-hop route evenly between the two physical links.
    PacketHeaderPool::reset();
#if TP_DUAL
    // One direction per RISC. All header writes and fabric setup can hide
    // behind the layer matmuls. No header is reused during the launch.
    static_assert(chunks <= NUM_PACKET_HEADERS / MaxDMProcessorsPerCoreType);
    volatile PACKET_HEADER_TYPE* packets[chunks];
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t size = c + 1 < chunks ? chunk : payload - c * chunk;
        const uint64_t dest = safe_get_noc_addr(x, y, buffer + chunk * c, 0);
        const uint64_t sem = safe_get_noc_addr(x, y, recv, 0);
        const uint8_t hops = (link + c) % 2 ? 1 : 2;
        const uint8_t count = TP_REVERSE ? 3 - hops : hops;
        packets[c] = PacketHeaderPool::allocate_header();
        packets[c]->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, count});
        packets[c]->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dest, sem, 1, true}, size);
    }
    fabric.open_finish();
    auto& conn = TP_REVERSE ? fabric.get_backward_connection() : fabric.get_forward_connection();
#if TP_STATEFUL
    conn.setup_stateful_send_cmd_bufs();
#endif
    // Both RISCs wait on the same launch-local counter. Neither resets it.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6)), 42);
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t size = c + 1 < chunks ? chunk : payload - c * chunk;
        conn.wait_for_empty_write_slot();
#if TP_STATEFUL
        conn.send_current_slot_stateful_non_blocking(buffer + chunk * c, size, (uint32_t)packets[c]);
#else
        conn.send_current_slot_non_blocking(buffer + chunk * c, size, (uint32_t)packets[c]);
#endif
    }
#else
#if TP_HEADERS
    // The outgoing helper owns this slab. Remote packets arrive on
    // other helpers. Keep a distinct header for each send until close.
    static_assert(TP_FP32 && TP_SPLIT_RX && BATCH_SIZE >= 4 && BATCH_SIZE <= 16);
    static_assert(payload + 2 * chunks * sizeof(PACKET_HEADER_TYPE) <= 172032);
    static_assert(payload % alignof(PACKET_HEADER_TYPE) == 0);
    auto* stored = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(buffer + payload);
    // A prior launch at another width may have staged model data
    // here. Do not leave it in reserved header bytes.
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buffer + payload);
    for (uint32_t i = 0; i < 2 * chunks * sizeof(PACKET_HEADER_TYPE) / sizeof(uint32_t); ++i) {
        words[i] = 0;
    }
    constexpr uint32_t cap = chunks;
#else
    constexpr uint32_t cap = TP_GROUPED ? 6 : 4;
#endif
    constexpr uint32_t depth = chunks < cap ? chunks : cap;
    volatile PACKET_HEADER_TYPE* forward[depth];
    volatile PACKET_HEADER_TYPE* backward[depth];
    auto prepare = [&](uint32_t c, uint32_t h) {
        const uint32_t size = c + 1 < chunks ? chunk : payload - c * chunk;
        const uint64_t dest = safe_get_noc_addr(x, y, buffer + chunk * c, 0);
        const uint64_t sem = safe_get_noc_addr(x, y, recv, 0);
        const uint8_t hops = (link + c) % 2 ? 1 : 2;
        forward[h]->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
        backward[h]->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(3 - hops)});
        const auto cmd = tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dest, sem, 1, true};
        forward[h]->to_noc_fused_unicast_write_atomic_inc(cmd, size);
        backward[h]->to_noc_fused_unicast_write_atomic_inc(cmd, size);
    };
    for (uint32_t i = 0; i < depth; ++i) {
#if TP_HEADERS
        forward[i] = stored + 2 * i;
        backward[i] = stored + 2 * i + 1;
#else
        forward[i] = PacketHeaderPool::allocate_header();
        backward[i] = PacketHeaderPool::allocate_header();
#endif
        prepare(i, i);
    }
    fabric.open_finish();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6)), 42);
    for (uint32_t c = 0; c < chunks; ++c) {
        uint32_t h = c % depth;
        if (c >= depth) {
            if (!TP_GROUPED || h == 0) {
                noc_async_writes_flushed();
            }
            prepare(c, h);
        }
        const uint32_t size = c + 1 < chunks ? chunk : payload - c * chunk;
        auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* header) {
            conn.wait_for_empty_write_slot();
#if TP_HEADERS == 2
            conn.send_current_slot_non_blocking(buffer + chunk * c, size, (uint32_t)header);
#else
            conn.send_payload_without_header_non_blocking_from_address(buffer + chunk * c, size);
            conn.send_payload_flush_non_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));
#endif
        };
        send(fabric.get_forward_connection(), forward[h]);
        send(fabric.get_backward_connection(), backward[h]);
    }

#endif
#if !TP_REVERSE
    // The forward sender alone marks receiver completion. The output
    // workers only read this slab. Its next writer is two layers later,
    // after both data movers have closed these connections.
    const uint32_t notify = get_semaphore(7 + link);
#ifdef TP_SPLIT_RX
    // One local completion from each of the three remote-rank helpers.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(notify), 3);
#else
    auto* received = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv);
    noc_semaphore_wait(received, chunks * 3);
    noc_semaphore_set(received, 0);
#endif
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(notify), 1);
    noc_semaphore_set_multicast(notify, get_noc_multicast_addr(lo & 255, lo >> 8, hi & 255, hi >> 8, notify), 100);
    noc_async_write_barrier();
#endif
    fabric.close();
}
