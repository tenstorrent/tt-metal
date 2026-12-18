// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Adapted from gather.cpp for striped distribution to DRAM writers.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    const auto rank = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
    const auto barrier_addr = get_arg_val<uint32_t>(2), x = get_arg_val<uint32_t>(3), y = get_arg_val<uint32_t>(4);
    size_t arg_idx = 5 + workers;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
    PacketHeaderPool::reset();
    auto& fwd = fabric.get_forward_connection();
    auto& bwd = fabric.get_backward_connection();
    auto* h0 = PacketHeaderPool::allocate_header();
    auto* h1 = PacketHeaderPool::allocate_header();
    const auto barrier = safe_get_noc_addr(x, y, barrier_addr, 0);
    h0->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, 2});
    h1->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, 1});
    h0->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{barrier, 1});
    h1->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{barrier, 1});
    fabric.open_finish();
    // No receive CB can be written until all helpers have entered on all ranks.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), workers);
    fwd.wait_for_empty_write_slot();
    fwd.send_payload_flush_non_blocking_from_address((uint32_t)h0, sizeof(PACKET_HEADER_TYPE));
    bwd.wait_for_empty_write_slot();
    bwd.send_payload_flush_non_blocking_from_address((uint32_t)h1, sizeof(PACKET_HEADER_TYPE));
    auto arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
    noc_semaphore_wait(arrived, 3);
    noc_semaphore_set(arrived, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        cb_wait_front(15, 1);
        const auto src = get_read_ptr(15);
        const auto xy = get_arg_val<uint32_t>(5 + r % workers);
        const auto tx = xy >> 16, ty = xy & 65535;
        const auto slot = get_write_ptr(4) + (r / workers) * 6144 + rank * 1536;
        const auto dst = safe_get_noc_addr(tx, ty, slot, 0);
        const auto ready = safe_get_noc_addr(tx, ty, get_semaphore(1), 0);
        noc_async_write(src, get_noc_addr(tx, ty, slot), 1536);
        noc_async_writes_flushed();
        h0->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, 2});
        h1->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, 1});
        const tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader cmd{dst, ready, 1, true};
        h0->to_noc_fused_unicast_write_atomic_inc(cmd, 1536);
        h1->to_noc_fused_unicast_write_atomic_inc(cmd, 1536);
        fwd.wait_for_empty_write_slot();
        fwd.send_payload_without_header_non_blocking_from_address(src, 1536);
        fwd.send_payload_flush_non_blocking_from_address((uint32_t)h0, sizeof(PACKET_HEADER_TYPE));
        bwd.wait_for_empty_write_slot();
        bwd.send_payload_without_header_non_blocking_from_address(src, 1536);
        bwd.send_payload_flush_non_blocking_from_address((uint32_t)h1, sizeof(PACKET_HEADER_TYPE));
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(tx, ty, get_semaphore(1)), 1);
        cb_pop_front(15, 1);
    }
    noc_async_atomic_barrier();
    fabric.close();
}
