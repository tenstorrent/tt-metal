// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "hostdev/fabric_edm_packet_header.hpp"

// Metal 2.0 kernel. Common runtime args:
//   packet_payload_size_bytes, teardown_signal_address,
//   virt_noc_x, virt_noc_y (virtual NOC coordinates of the target core on the neighbouring chip),
//   remote_buffer_addr (address of the buffer on the neighbouring chip).
// Fabric connection: bound as fabric::to_dest, to the neighbouring chip.

// Constants for teardown protocol
constexpr uint32_t WORKER_KEEP_RUNNING = 0;
constexpr uint32_t WORKER_TEARDOWN = 1;

void kernel_main() {
    const uint32_t packet_payload_size_bytes = get_arg(args::packet_payload_size_bytes);
    const uint32_t teardown_signal_address = get_arg(args::teardown_signal_address);
    const uint32_t virt_noc_x = get_arg(args::virt_noc_x);
    const uint32_t virt_noc_y = get_arg(args::virt_noc_y);
    const uint32_t remote_buffer_addr = get_arg(args::remote_buffer_addr);

    // Build the fabric connection from its binding and open it
    auto fabric_connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_binding(fabric::to_dest);
    fabric_connection.open();

    // Initialize packet header from pool
    auto* packet_header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(
        PacketHeaderPool::allocate_header());

    // Point to teardown mailbox
    volatile uint32_t* teardown_signal =
        reinterpret_cast<volatile uint32_t*>(teardown_signal_address);
    *teardown_signal = 0;

    // Compute destination NOC address once
    uint64_t noc_addr = get_noc_addr(virt_noc_x, virt_noc_y, remote_buffer_addr);

    // Total size to send (header + payload)
    const size_t total_send_size = packet_payload_size_bytes;

    // Main traffic generation loop
    while (*teardown_signal == WORKER_KEEP_RUNNING) {
        // Build packet header with routing info
        // Set chip routing (unicast to destination chip)
        packet_header->to_chip_unicast(1);
        // Set NOC write command
        packet_header->to_noc_unicast_write(
            tt::tt_fabric::NocUnicastCommandHeader{noc_addr},
            packet_payload_size_bytes);

        // Send via fabric connection
        fabric_connection.wait_for_empty_write_slot();
        fabric_connection.send_payload_flush_non_blocking_from_address(
            reinterpret_cast<uint32_t>(packet_header),
            total_send_size);
    }
    DPRINT("TEARDOWN\n");

    // Graceful shutdown - close fabric connection
    fabric_connection.close();
}
