// SPDX-License-Identifier: Apache-2.0
// Adapted from models/demos/gpt_oss/tt/fused_decode/kernels/boundary_sender.cpp.
// Keep the fabric connections open across both ordered argmax exchanges.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "layout.hpp"

void kernel_main() {
    using namespace sample;
    const uint32_t work = get_arg_val<uint32_t>(0);
    const uint32_t rank = get_arg_val<uint32_t>(1);
    const uint32_t x = get_arg_val<uint32_t>(2), y = get_arg_val<uint32_t>(3);
    size_t arg_idx = 6;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
    PacketHeaderPool::reset();
    volatile PACKET_HEADER_TYPE* headers[4];
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t round = i / 2;
        const uint32_t dst = work + slots + (tp * round + rank) * line;
        const auto sem = safe_get_noc_addr(x, y, get_arg_val<uint32_t>(4 + round), 0);
        headers[i] = PacketHeaderPool::allocate_header();
        headers[i]->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(2 - i % 2)});
        headers[i]->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{safe_get_noc_addr(x, y, dst, 0), sem, 1, true}, line);
    }
    fabric.open_finish();
    for (uint32_t round = 0; round < 2; ++round) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(payload_sem)), round + 1);
        const uint32_t src = work + payload + round * line;
        noc_async_write(src, get_noc_addr(work + slots + (tp * round + rank) * line), line);
        auto& fwd = fabric.get_forward_connection();
        fwd.wait_for_empty_write_slot();
        fwd.send_payload_without_header_non_blocking_from_address(src, line);
        fwd.send_payload_flush_non_blocking_from_address((uint32_t)headers[2 * round], sizeof(PACKET_HEADER_TYPE));
        auto& bwd = fabric.get_backward_connection();
        bwd.wait_for_empty_write_slot();
        bwd.send_payload_without_header_non_blocking_from_address(src, line);
        bwd.send_payload_flush_non_blocking_from_address((uint32_t)headers[2 * round + 1], sizeof(PACKET_HEADER_TYPE));
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(4 + round)), 1);
        noc_async_atomic_barrier();
    }
    fabric.close();
}
