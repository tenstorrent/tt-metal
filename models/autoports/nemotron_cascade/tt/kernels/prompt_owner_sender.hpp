// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#if TP_OWNER_STEP
#include "prompt_admission.hpp"
#endif

// Gather one row per peer, then broadcast our FP32 row.
void kernel_main() {
    static_assert(SENDER && WORKER_PAIRS && PAIRED && !TP_DUAL);
#ifdef TP_FP32
    constexpr uint32_t columns = 42;
#else
    constexpr uint32_t columns = 21;
#endif
    constexpr uint32_t payload = columns * 4096;
#if !TP_OWNER_STEP
    constexpr uint32_t lead = TP_OWNER > 1 ? 16 : 42;
    constexpr uint32_t total = lead * 64 + (42 - lead);
#endif
    const uint32_t base = get_arg_val<uint32_t>(7);
    const uint32_t rank = (get_arg_val<uint32_t>(0) - base) / 4096;
    const uint32_t link = get_arg_val<uint32_t>(4);
    const uint32_t lo = get_arg_val<uint32_t>(5);
    const uint32_t hi = get_arg_val<uint32_t>(6);
    const auto announce = [&](uint32_t released) {
        const uint32_t ready = get_semaphore(7 + link);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), released);
        noc_semaphore_set_multicast(ready, get_noc_multicast_addr(lo & 255, lo >> 8, hi & 255, hi >> 8, ready), 100);
        noc_async_write_barrier();
    };

#ifdef TP_FP32
    const uint32_t stage = get_write_ptr(63);
    // Instead of sharing the global helper slots, publish this launch's
    // 168-tile allocation to all workers on a per-link semaphore.
    const uint32_t ticket = stage;
    announce(stage);
#else
    const uint32_t stage = base;
    constexpr uint32_t ticket = 0;
#endif
    size_t arg = 57;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    PacketHeaderPool::reset();
    constexpr uint32_t depth = 12;
    static_assert(depth <= NUM_PACKET_HEADERS / MaxDMProcessorsPerCoreType);
    volatile PACKET_HEADER_TYPE* headers[depth];
    for (uint32_t h = 0; h < depth; ++h) {
        headers[h] = PacketHeaderPool::allocate_header();
    }
    fabric.open_finish();
    const auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* header, uint32_t src) {
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(src, 4096);
        conn.send_payload_flush_non_blocking_from_address((uint32_t)header, sizeof(PACKET_HEADER_TYPE));
    };
    const auto packet = [&](uint32_t xy, uint32_t offset, uint32_t gate) {
        const uint64_t dest = safe_get_noc_addr(xy & 255, xy >> 8, base + offset + rank * 4096, 0);
        const uint64_t signal = safe_get_noc_addr(xy & 255, xy >> 8, gate, 0);
        return tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dest, signal, 1, true};
    };
    auto* inputs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    auto* outputs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    auto& fwd = fabric.get_forward_connection();
    auto& bwd = fabric.get_backward_connection();
    for (uint32_t group = 0; group < GROUPS; ++group) {
#if TP_OWNER_STEP
        prompt_admission::Window pair_window;
        noc_semaphore_wait_min(inputs, pair_window.required);
#else
        noc_semaphore_wait_min(inputs, lead * 64);
#endif
        for (uint32_t pair = 0; pair < columns; ++pair) {
#if TP_OWNER_STEP
            if (pair == 1 * pair_window.end) {
                pair_window.advance();
                noc_semaphore_wait_min(inputs, pair_window.required);
            }
#else
            if (pair == lead * columns / 42) {
                noc_semaphore_wait(inputs, total);
            }
#endif
            const uint32_t off = (pair % 4) * 3;
            if (pair && off == 0) {
                noc_async_writes_flushed();
            }
#ifdef TP_FP32
            const uint32_t xy = get_arg_val<uint32_t>((pair & 1 ? 36 : 11) + pair / 2);
#else
            const uint32_t xy = get_arg_val<uint32_t>(11 + pair);
#endif
            const auto op = packet(xy, 0, get_arg_val<uint32_t>(32));
            const uint32_t src = stage + pair * 4096;
            for (uint32_t step = 0; step < 3; ++step) {
                auto* h = headers[off + step];
                h->to_chip_unicast(step == 2 ? 2 : 1);
                h->to_noc_fused_unicast_write_atomic_inc(op, 4096);
                const uint32_t row = src + step * payload;
                if (step == 0 || (step == 2 && ((pair ^ link ^ group) & 1))) {
                    send(fwd, h, row);
                } else {
                    send(bwd, h, row);
                }
            }
        }
        noc_async_writes_flushed();
        noc_semaphore_set(inputs, 0);
        announce(ticket + 2 * group + 1);

#if TP_OWNER_STEP
        prompt_admission::Window col_window;
        noc_semaphore_wait_min(outputs, col_window.required);
#else
        noc_semaphore_wait_min(outputs, lead * 64);
#endif
        for (uint32_t col = 0; col < 42; ++col) {
#if TP_OWNER_STEP
            if (col == 2 * col_window.end) {
                col_window.advance();
                noc_semaphore_wait_min(outputs, col_window.required);
            }
#else
            if (col == lead) {
                noc_semaphore_wait(outputs, total);
            }
#endif
            const uint32_t off = (col % 6) * 2;
            if (col && off == 0) {
                noc_async_writes_flushed();
            }
            const uint32_t xy = get_arg_val<uint32_t>((col & 1 ? 36 : 11) + col / 2);
            const auto op = packet(xy, 49152, get_arg_val<uint32_t>(35));
#ifdef TP_FP32
            const uint32_t src = stage + 3 * payload + col * 4096;
#else
            const uint32_t src = base + (col < 21 ? 3 * payload + col * 4096 : (col - 21) * 4096);
#endif
            const uint8_t hops = ((col ^ link ^ group) & 1) ? 2 : 1;
            auto* a = headers[off];
            auto* b = headers[off + 1];
            a->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
            b->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(3 - hops)});
            a->to_noc_fused_unicast_write_atomic_inc(op, 4096);
            b->to_noc_fused_unicast_write_atomic_inc(op, 4096);
            send(fwd, a, src);
            send(bwd, b, src);
        }
        noc_async_writes_flushed();
        noc_semaphore_set(outputs, 0);
        announce(ticket + 2 * group + 2);
    }
    fabric.close();
}
