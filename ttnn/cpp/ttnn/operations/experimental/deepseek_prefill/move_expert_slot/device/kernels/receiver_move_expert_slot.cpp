// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Receiver lane of a remote move: tells the sender lane that dst is free, then waits until every chunk landed.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

void kernel_main() {
    size_t arg = 0;
    const uint32_t hops = get_arg_val<uint32_t>(arg++);
    const uint32_t ready_sem_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t done_sem_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t ready_bit = get_arg_val<uint32_t>(arg++);
    const uint32_t peer_noc_x = get_arg_val<uint32_t>(arg++);
    const uint32_t peer_noc_y = get_arg_val<uint32_t>(arg++);

    auto connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    connection.open();
    auto* header = PacketHeaderPool::allocate_header();
    fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::LowLatencyPacketHeader*>(header), hops);
    header->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
        get_noc_addr(peer_noc_x, peer_noc_y, ready_sem_addr), ready_bit});
    connection.wait_for_empty_write_slot();
    connection.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(header), sizeof(PACKET_HEADER_TYPE));
    while (connection.get_num_free_write_slots() != connection.num_buffers_per_channel) {
    }
    connection.close();

    auto* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_sem_addr);
    noc_semaphore_wait(done, 1);
    noc_semaphore_set(done, 0);
}
