// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Fused embedding exchange adapted from GPT-OSS fused_decode/kernels/boundary_sender.cpp.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr uint32_t distributed = get_compile_time_arg_val(1);
    constexpr uint32_t stride = distributed ? 6144 : 18432;
    const auto first = get_arg_val<uint32_t>(0) + (distributed ? get_write_ptr(8) : 0);
    const auto x = get_arg_val<uint32_t>(1);
    const auto y = get_arg_val<uint32_t>(2);
    const auto barrier_addr = get_arg_val<uint32_t>(3);
    const auto done_addr = get_arg_val<uint32_t>(4);
    size_t arg_idx = 5;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
    PacketHeaderPool::reset();
    auto& fwd = fabric.get_forward_connection();
    auto& bwd = fabric.get_backward_connection();
    auto* h0 = PacketHeaderPool::allocate_header();
    auto* h1 = PacketHeaderPool::allocate_header();
    const auto barrier = safe_get_noc_addr(x, y, barrier_addr, 0);
    const auto done = safe_get_noc_addr(x, y, done_addr, 0);
    h0->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, 2});
    h1->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, 1});
    h0->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{barrier, 1});
    h1->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{barrier, 1});
    fabric.open_finish();
    // Each receiver must have finished its previous use of the residual before the
    // first remote write. The next barrier cannot complete until this exchange ends.
    fwd.wait_for_empty_write_slot();
    fwd.send_payload_flush_non_blocking_from_address((uint32_t)h0, sizeof(PACKET_HEADER_TYPE));
    bwd.wait_for_empty_write_slot();
    bwd.send_payload_flush_non_blocking_from_address((uint32_t)h1, sizeof(PACKET_HEADER_TYPE));
    auto arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
    noc_semaphore_wait(arrived, 3);
    noc_semaphore_set(arrived, 0);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), 1);
    for (uint32_t r = 0; r < batch; ++r) {
        const auto src = first + stride * r;
        const auto dest = safe_get_noc_addr(x, y, src, 0);
        noc_async_writes_flushed();
        h0->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, 2});
        h1->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, 1});
        if (r + 1 == batch) {
            const tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader cmd{dest, done, 1, true};
            h0->to_noc_fused_unicast_write_atomic_inc(cmd, 1536);
            h1->to_noc_fused_unicast_write_atomic_inc(cmd, 1536);
        } else {
            h0->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dest}, 1536);
            h1->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dest}, 1536);
        }
        fwd.wait_for_empty_write_slot();
        fwd.send_payload_without_header_non_blocking_from_address(src, 1536);
        fwd.send_payload_flush_non_blocking_from_address((uint32_t)h0, sizeof(PACKET_HEADER_TYPE));
        bwd.wait_for_empty_write_slot();
        bwd.send_payload_without_header_non_blocking_from_address(src, 1536);
        bwd.send_payload_flush_non_blocking_from_address((uint32_t)h1, sizeof(PACKET_HEADER_TYPE));
    }
    fabric.close();
}
