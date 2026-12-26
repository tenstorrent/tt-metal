// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Each chip contributes 16 contiguous 2048-token vocabulary ranges. Two
// independent links route eight ranges each to the same 8x8 receiver grid.
// For batches wider than four, send each row only to its sampling rank.
// Every rank owns at least one row, including padding, so observing all
// incoming ranges still proves the other three senders are live.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    const uint32_t buffer = get_arg_val<uint32_t>(0);
    const uint32_t recv = get_arg_val<uint32_t>(1);
    const uint32_t y = get_arg_val<uint32_t>(2);
    const uint32_t link = get_arg_val<uint32_t>(11);
    const uint32_t rank = get_arg_val<uint32_t>(12);
    size_t arg = 16;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    PacketHeaderPool::reset();
    volatile PACKET_HEADER_TYPE* fwd[4];
    volatile PACKET_HEADER_TYPE* bwd[4];
    for (uint32_t i = 0; i < 4; ++i) {
        fwd[i] = PacketHeaderPool::allocate_header();
        bwd[i] = PacketHeaderPool::allocate_header();
    }
    fabric.open_finish();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 32);
    for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t x = get_arg_val<uint32_t>(3 + i);
            const uint32_t h = i % 4;
#ifdef OWNER_ONLY
            const uint32_t p = buffer + 4096 * (row / 4);
#else
            const uint32_t p = buffer + 4096 * row;
#endif
            const uint32_t src = get_write_ptr(0) + (row * 8 + i) * 4096;
            const auto dst = safe_get_noc_addr(x, y, p, 0);
            const auto sem = safe_get_noc_addr(x, y, recv, 0);
            if (row || i >= 4) {
                noc_async_writes_flushed();
            }
            auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* hdr, uint8_t hops) {
#ifdef OWNER_ONLY
                hdr->to_chip_unicast(hops);
#else
                hdr->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
#endif
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true}, 4096);
                conn.wait_for_empty_write_slot();
                conn.send_payload_without_header_non_blocking_from_address(src, 4096);
                conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
            };
#ifdef OWNER_ONLY
            const uint32_t hops = (row - rank) & 3;
            if (hops == 0) {
                noc_async_write(src, get_noc_addr(x, y, p), 4096);
            } else if (hops == 1 || (hops == 2 && (i & 1))) {
                send(fabric.get_forward_connection(), fwd[h], hops);
            } else {
                send(fabric.get_backward_connection(), bwd[h], 4 - hops);
            }
#else
            send(fabric.get_forward_connection(), fwd[h], 1 + i % 2);
            send(fabric.get_backward_connection(), bwd[h], 2 - i % 2);
            noc_async_write(src, get_noc_addr(x, y, p), 4096);
#endif
        }
    }
    noc_async_write_barrier();
#ifdef OWNER_ONLY
    const uint32_t packets = (BATCH_SIZE + 3 - rank) / 4;
#else
    constexpr uint32_t packets = BATCH_SIZE;
#endif
    for (uint32_t i = 0; i < 8; ++i) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(3 + i), y, recv), packets);
    }
    // By the time any chip can finish its local sample, every source has
    // opened this program and published logits. CB1 and semaphore 4 are
    // consequently live on every helper until this final exchange completes.
    if (BATCH_SIZE > 1 && !link) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 1);
        const uint32_t base = get_write_ptr(1);
        const uint32_t src = base + rank * 64;
        const uint32_t mx = get_arg_val<uint32_t>(14), my = get_arg_val<uint32_t>(15);
        auto emit = [&](auto& conn, volatile PACKET_HEADER_TYPE* hdr, uint8_t hops) {
            hdr->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
            hdr->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    safe_get_noc_addr(mx, my, src, 0), safe_get_noc_addr(mx, my, get_semaphore(4), 0), 1, true},
                64);
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(src, 64);
            conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
        };
        emit(fabric.get_forward_connection(), fwd[0], 2);
        emit(fabric.get_backward_connection(), bwd[0], 1);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4)), 3);
        auto* blocks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
        for (uint32_t i = 0; i < 16; ++i) {
            blocks[64 + i] = i < BATCH_SIZE ? blocks[(i % 4) * 16 + i] : 0;
        }
        const InterleavedAddrGen<true> ids = {.bank_base_address = get_arg_val<uint32_t>(13), .page_size = 64};
        noc_async_write_page(0, ids, base + 256);
        noc_async_write_barrier();
    }
    fabric.close();
    noc_async_atomic_barrier();
}
