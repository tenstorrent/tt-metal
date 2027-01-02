// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/socket_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

template <typename DataDfb>
FORCE_INLINE void write_data_to_remote_core(
    DataDfb& data,
    tt::tt_fabric::WorkerToFabricEdmSender& fabric_connection,
    uint64_t dst_addr,
    uint32_t packet_size,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* data_packet_header) {
    data.wait_front(1);
    data_packet_header->to_noc_unicast_write(NocUnicastCommandHeader{dst_addr}, packet_size);
    fabric_connection.wait_for_empty_write_slot();
    fabric_connection.send_payload_without_header_non_blocking_from_address(data.get_read_ptr(), packet_size);
    fabric_connection.send_payload_flush_blocking_from_address(
        (uint32_t)data_packet_header, sizeof(PACKET_HEADER_TYPE));
    data.pop_front(1);
}

void kernel_main() {
    constexpr uint32_t socket_block_size = get_arg(args::socket_block_size);  // This is assumed to be aligned
    constexpr uint32_t socket_page_size = get_arg(args::socket_page_size);
    constexpr uint32_t num_pages_per_packet = get_arg(args::num_pages_per_packet);
    constexpr uint32_t num_whole_packets_per_page = get_arg(args::num_whole_packets_per_page);
    constexpr uint32_t partial_packet_size = get_arg(args::partial_packet_size);
    constexpr uint32_t whole_packet_size = get_arg(args::whole_packet_size);
    constexpr bool socket_storage_in_dram = get_arg(args::socket_storage_in_dram);

    // This core's share of the tensor, and the receiver bank that holds its socket FIFO
    const uint32_t bank_id = get_arg(args::bank_id);
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t num_whole_packets = get_arg(args::num_whole_packets);
    const uint32_t num_pages_remainder = get_arg(args::num_pages_remainder);

    DataflowBuffer data(dfb::data);

    auto fabric_connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_binding(fabric::to_receiver);

    // One header for the data writes, one for the socket's control writes
    auto* data_packet_header = PacketHeaderPool::allocate_header();
    auto* socket_packet_header = PacketHeaderPool::allocate_header();
    fabric_connection.open();

    SocketSenderInterface sender_socket = create_sender_socket_interface(mesh_socket::to_receiver);
    set_sender_socket_page_size(sender_socket, socket_block_size);

    // Only one downstream in this op
    sender_downstream_encoding downstream_enc = get_downstream_encoding(sender_socket, 0);
    fabric_set_unicast_route(data_packet_header, downstream_enc);

    constexpr auto fifo_bank_type = socket_storage_in_dram ? AllocatorBankType::DRAM : AllocatorBankType::L1;
    const uint64_t receiver_noc_coord_addr = AllocatorBank<fifo_bank_type>{}.get_noc_addr_from_bank_id(
        bank_id, 0, tt::tt_fabric::connection_interface::edm_fabric_write_noc_index);

    if constexpr (num_pages_per_packet > 0) {
        constexpr uint32_t full_packet_size = num_pages_per_packet * socket_page_size;
        const uint32_t remainder_packet_size = num_pages_remainder * socket_page_size;

        for (uint32_t i = 0; i < num_whole_packets; ++i) {
            socket_reserve_pages(sender_socket, 1);
            uint64_t dst_addr = receiver_noc_coord_addr + sender_socket.write_ptr + sender_socket.downstream_fifo_addr;
            write_data_to_remote_core(data, fabric_connection, dst_addr, full_packet_size, data_packet_header);
            socket_push_pages(sender_socket, 1);
            fabric_socket_notify_receiver(sender_socket, fabric_connection, socket_packet_header);
        }

        if (num_pages_remainder > 0) {
            socket_reserve_pages(sender_socket, 1);
            uint64_t dst_addr = receiver_noc_coord_addr + sender_socket.write_ptr + sender_socket.downstream_fifo_addr;
            write_data_to_remote_core(data, fabric_connection, dst_addr, remainder_packet_size, data_packet_header);
            socket_push_pages(sender_socket, 1);
            fabric_socket_notify_receiver(sender_socket, fabric_connection, socket_packet_header);
        }

    }
    // Large pages. We pack page chunks into a single packet.
    else {
        for (uint32_t i = 0; i < num_pages; ++i) {
            socket_reserve_pages(sender_socket, 1);
            uint64_t dst_addr = receiver_noc_coord_addr + sender_socket.write_ptr + sender_socket.downstream_fifo_addr;
            for (uint32_t j = 0; j < num_whole_packets_per_page; ++j) {
                write_data_to_remote_core(data, fabric_connection, dst_addr, whole_packet_size, data_packet_header);
                dst_addr += whole_packet_size;
            }
            if constexpr (partial_packet_size > 0) {
                write_data_to_remote_core(data, fabric_connection, dst_addr, partial_packet_size, data_packet_header);
            }
            socket_push_pages(sender_socket, 1);
            fabric_socket_notify_receiver(sender_socket, fabric_connection, socket_packet_header);
        }
    }
    update_socket_config(sender_socket);
    fabric_connection.close();
}
