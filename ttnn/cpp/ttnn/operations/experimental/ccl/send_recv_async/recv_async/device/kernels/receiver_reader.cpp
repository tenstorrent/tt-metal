// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/socket_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

// Reads one socket block from this core's DRAM FIFO bank.
template <typename ScratchDfb>
FORCE_INLINE void read_data_from_socket(
    const Noc& noc,
    ScratchDfb& scratch,
    SocketReceiverInterface& receiver_socket,
    tt::tt_fabric::WorkerToFabricEdmSender& fabric_connection,
    uint32_t bank_id,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* socket_packet_header,
    uint32_t num_pages,
    uint32_t page_size) {
    socket_wait_for_pages(receiver_socket, 1);
    scratch.reserve_back(num_pages);
    noc.async_read(
        AllocatorBank<AllocatorBankType::DRAM>{},
        scratch,
        num_pages * page_size,
        {.bank_id = bank_id, .addr = receiver_socket.read_ptr},
        {});
    noc.async_read_barrier();
    scratch.push_back(num_pages);
    socket_pop_pages(receiver_socket, 1);
    fabric_socket_notify_sender(receiver_socket, fabric_connection, socket_packet_header);
}

void kernel_main() {
    constexpr uint32_t socket_block_size = get_arg(args::socket_block_size);  // This is assumed to be aligned
    constexpr uint32_t socket_page_size = get_arg(args::socket_page_size);
    constexpr uint32_t num_pages_per_block = get_arg(args::num_pages_per_block);

    // This core's share of the tensor, and the DRAM bank that holds its socket FIFO
    const uint32_t bank_id = get_arg(args::bank_id);
    const uint32_t num_blocks = get_arg(args::num_blocks);
    const uint32_t block_remainder_pages = get_arg(args::block_remainder_pages);

    Noc noc;
    DataflowBuffer scratch(dfb::scratch);

    auto fabric_connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_binding(fabric::to_sender);
    auto* socket_packet_header = PacketHeaderPool::allocate_header();
    fabric_connection.open();

    SocketReceiverInterface receiver_socket = create_receiver_socket_interface(mesh_socket::from_sender);
    set_receiver_socket_page_size(receiver_socket, socket_block_size);

    for (uint32_t i = 0; i < num_blocks; ++i) {
        read_data_from_socket(
            noc,
            scratch,
            receiver_socket,
            fabric_connection,
            bank_id,
            socket_packet_header,
            num_pages_per_block,
            socket_page_size);
    }

    if (block_remainder_pages > 0) {
        read_data_from_socket(
            noc,
            scratch,
            receiver_socket,
            fabric_connection,
            bank_id,
            socket_packet_header,
            block_remainder_pages,
            socket_page_size);
    }
    update_socket_config(receiver_socket);
    fabric_connection.close();
}
