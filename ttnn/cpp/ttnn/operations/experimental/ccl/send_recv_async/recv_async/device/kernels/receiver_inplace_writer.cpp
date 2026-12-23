// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/socket_api.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    constexpr uint32_t output_page_size = get_arg(args::output_page_size);  // This is assumed to be aligned
    constexpr uint32_t socket_block_size = get_arg(args::socket_block_size);
    constexpr uint32_t socket_page_size = get_arg(args::socket_page_size);
    constexpr uint32_t num_pages_per_packet = get_arg(args::num_pages_per_packet);

    // This core's share of the tensor
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t page_start_offset = get_arg(args::page_start_offset);
    const uint32_t num_whole_packets = get_arg(args::num_whole_packets);
    const uint32_t num_pages_remainder = get_arg(args::num_pages_remainder);

    const auto output = TensorAccessor(tensor::output);

    Noc noc;

    auto fabric_connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_binding(fabric::to_sender);
    auto* socket_packet_header = PacketHeaderPool::allocate_header();
    fabric_connection.open();

    SocketReceiverInterface receiver_socket = create_receiver_socket_interface(mesh_socket::from_sender);
    set_receiver_socket_page_size(receiver_socket, socket_block_size);

    // Small pages. We write multiple pages from a single packet.
    uint32_t page_index = page_start_offset;

    if constexpr (num_pages_per_packet > 0) {
        for (uint32_t i = 0; i < num_whole_packets; ++i) {
            socket_wait_for_pages(receiver_socket, 1);
            uint32_t l1_read_addr = receiver_socket.read_ptr;
            for (uint32_t j = 0; j < num_pages_per_packet; ++j) {
                noc.async_write(
                    CoreLocalMem<uint8_t>(l1_read_addr), output, output_page_size, {}, {.page_id = page_index});
                page_index++;
                l1_read_addr += socket_page_size;
            }
            socket_pop_pages(receiver_socket, 1);
            noc.async_writes_flushed();
            fabric_socket_notify_sender(receiver_socket, fabric_connection, socket_packet_header);
        }

        if (num_pages_remainder > 0) {
            socket_wait_for_pages(receiver_socket, 1);
            uint32_t l1_read_addr = receiver_socket.read_ptr;
            for (uint32_t j = 0; j < num_pages_remainder; ++j) {
                noc.async_write(
                    CoreLocalMem<uint8_t>(l1_read_addr), output, output_page_size, {}, {.page_id = page_index});
                page_index++;
                l1_read_addr += socket_page_size;
            }
            socket_pop_pages(receiver_socket, 1);
            noc.async_writes_flushed();
            fabric_socket_notify_sender(receiver_socket, fabric_connection, socket_packet_header);
        }

    }
    // Large pages. We write page chunks from multiple packets.
    else {
        for (uint32_t i = 0; i < num_pages; ++i) {
            socket_wait_for_pages(receiver_socket, 1);
            noc.async_write(
                CoreLocalMem<uint8_t>(receiver_socket.read_ptr), output, output_page_size, {}, {.page_id = page_index});
            page_index++;
            socket_pop_pages(receiver_socket, 1);
            noc.async_writes_flushed();
            fabric_socket_notify_sender(receiver_socket, fabric_connection, socket_packet_header);
        }
    }
    update_socket_config(receiver_socket);
    fabric_connection.close();
}
