// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/socket_api.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

// direct_dest_info layout (must match send_direct_async/device/kernels/sender_direct_writer.cpp).
constexpr uint32_t DEST_VALID_OFFSET = 0;
constexpr uint32_t DEST_OUTPUT_ADDR_OFFSET = 4;

FORCE_INLINE void fabric_inline_write_upstream(
    const SocketReceiverInterface& receiver_socket,
    tt::tt_fabric::WorkerToFabricEdmSender& fabric_connection,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* packet_header_addr,
    uint64_t dst_noc_addr,
    uint32_t value) {
    fabric_set_unicast_route(packet_header_addr, receiver_socket);
    packet_header_addr->to_noc_unicast_inline_write(NocUnicastInlineWriteCommandHeader{dst_noc_addr, value});
    fabric_connection.wait_for_empty_write_slot();
    fabric_connection.send_payload_flush_blocking_from_address(
        (uint32_t)packet_header_addr, sizeof(PACKET_HEADER_TYPE));
}

void kernel_main() {
    constexpr uint32_t handshake_page_size = get_arg(args::handshake_page_size);

    const auto output = TensorAccessor(tensor::output);
    const uint32_t output_base_addr = tensor_accessor::detail::TransferAccess::bank_base(output);
    // The sender writes the output through this address, so record the access here.
    tt_buf_rw::note_read_write<decltype(output)::DSpec::binding_id>();

    auto fabric_connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_binding(fabric::to_sender);
    auto* socket_packet_header_addr = PacketHeaderPool::allocate_header();
    fabric_connection.open();

    SocketReceiverInterface receiver_socket = create_receiver_socket_interface(mesh_socket::from_sender);
    set_receiver_socket_page_size(receiver_socket, handshake_page_size);

    //////////////////////////////////////////////////
    // STEP 1: receive the sender's advertised handshake-buffer address
    //////////////////////////////////////////////////
    socket_wait_for_pages(receiver_socket, 1);
    uint32_t sender_handshake_addr = 0;
    {
        const CoreLocalMem<volatile uint32_t> advertised(receiver_socket.read_ptr);
        const auto lock = advertised.scoped_lock(1);
        sender_handshake_addr = advertised[0];
    }
    socket_pop_pages(receiver_socket, 1);
    fabric_socket_notify_sender(receiver_socket, fabric_connection, socket_packet_header_addr);

    //////////////////////////////////////////////////
    // STEP 2: write the output address into the sender's handshake buffer, then the valid flag, so
    // the sender never observes a partially-written struct.
    //////////////////////////////////////////////////
    uint32_t upstream_noc_x = receiver_socket.d2d.upstream_noc_x;
    uint32_t upstream_noc_y = receiver_socket.d2d.upstream_noc_y;

    fabric_inline_write_upstream(
        receiver_socket,
        fabric_connection,
        socket_packet_header_addr,
        UnicastEndpoint{}.get_noc_unicast_addr(
            upstream_noc_x, upstream_noc_y, sender_handshake_addr + DEST_OUTPUT_ADDR_OFFSET, noc_index),
        output_base_addr);
    fabric_inline_write_upstream(
        receiver_socket,
        fabric_connection,
        socket_packet_header_addr,
        UnicastEndpoint{}.get_noc_unicast_addr(
            upstream_noc_x, upstream_noc_y, sender_handshake_addr + DEST_VALID_OFFSET, noc_index),
        1);

    //////////////////////////////////////////////////
    // STEP 3: wait for the completion token from the sender
    //////////////////////////////////////////////////
    socket_wait_for_pages(receiver_socket, 1);
    socket_pop_pages(receiver_socket, 1);
    fabric_socket_notify_sender(receiver_socket, fabric_connection, socket_packet_header_addr);

    update_socket_config(receiver_socket);
    fabric_connection.close();
}
