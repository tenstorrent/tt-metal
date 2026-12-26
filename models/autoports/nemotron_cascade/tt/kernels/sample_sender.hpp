// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Each chip contributes 16 contiguous 2048-token vocabulary ranges. Two
// independent links broadcast eight ranges each to the same 8x8 receiver grid.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    const uint32_t buffer = get_arg_val<uint32_t>(0);
    const uint32_t recv = get_arg_val<uint32_t>(1);
    const uint32_t y = get_arg_val<uint32_t>(2);
    size_t arg = 11;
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
            const uint32_t p = buffer + 4096 * row;
            const uint32_t src = get_write_ptr(0) + (row * 8 + i) * 4096;
            const auto dst = safe_get_noc_addr(x, y, p, 0);
            const auto sem = safe_get_noc_addr(x, y, recv, 0);
            if (row || i >= 4) {
                noc_async_writes_flushed();
            }
            auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* hdr, uint8_t hops) {
                hdr->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true}, 4096);
                conn.wait_for_empty_write_slot();
                conn.send_payload_without_header_non_blocking_from_address(src, 4096);
                conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
            };
            send(fabric.get_forward_connection(), fwd[h], 1 + i % 2);
            send(fabric.get_backward_connection(), bwd[h], 2 - i % 2);
            noc_async_write(src, get_noc_addr(x, y, p), 4096);
        }
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < 8; ++i) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(3 + i), y, recv), BATCH_SIZE);
    }
    fabric.close();
    noc_async_atomic_barrier();
}
