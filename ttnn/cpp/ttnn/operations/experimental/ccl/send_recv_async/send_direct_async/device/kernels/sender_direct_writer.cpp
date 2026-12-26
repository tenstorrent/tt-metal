// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/scratchpad.h"
#include "api/socket_api.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

// direct_dest_info layout (must match recv_direct_async/device/kernels/receiver_direct.cpp).
// Offsets are in bytes from the base of handshake page 0.
constexpr uint32_t DEST_VALID_OFFSET = 0;
constexpr uint32_t DEST_OUTPUT_ADDR_OFFSET = 4;

FORCE_INLINE void fabric_write_page(
    tt::tt_fabric::WorkerToFabricEdmSender& fabric_connection,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* data_packet_header_addr,
    uint32_t l1_read_addr,
    uint64_t dst_noc_addr,
    uint32_t size_bytes) {
    data_packet_header_addr->to_noc_unicast_write(NocUnicastCommandHeader{dst_noc_addr}, size_bytes);
    fabric_connection.wait_for_empty_write_slot();
    fabric_connection.send_payload_without_header_non_blocking_from_address(l1_read_addr, size_bytes);
    fabric_connection.send_payload_flush_blocking_from_address(
        (uint32_t)data_packet_header_addr, sizeof(PACKET_HEADER_TYPE));
}

void kernel_main() {
    constexpr uint32_t handshake_page_size = get_arg(args::handshake_page_size);
    constexpr uint32_t output_page_size = get_arg(args::output_page_size);
    constexpr uint32_t socket_page_size = get_arg(args::socket_page_size);
    constexpr uint32_t num_pages_per_packet = get_arg(args::num_pages_per_packet);
    constexpr uint32_t num_whole_packets_per_page = get_arg(args::num_whole_packets_per_page);
    constexpr uint32_t partial_packet_size = get_arg(args::partial_packet_size);
    constexpr uint32_t whole_packet_size = get_arg(args::whole_packet_size);
    constexpr uint32_t num_banks = get_arg(args::num_banks);
    constexpr bool enable_bank_packing = get_arg(args::enable_bank_packing);

    // This core's share of the tensor
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t page_start_offset = get_arg(args::page_start_offset);
    const uint32_t num_whole_packets = get_arg(args::num_whole_packets);
    const uint32_t num_pages_remainder = get_arg(args::num_pages_remainder);

    DataflowBuffer data(dfb::data);
    // Page 0 is the dest-info landing zone, page 1 stages the advertise payload.
    Scratchpad<volatile uint32_t> handshake(scratch::handshake);

    auto fabric_connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_binding(fabric::to_receiver);

    // Separate headers so the data path and the socket control path do not clobber each other.
    auto* data_packet_header_addr = PacketHeaderPool::allocate_header();
    auto* socket_packet_header_addr = PacketHeaderPool::allocate_header();
    fabric_connection.open();

    SocketSenderInterface sender_socket = create_sender_socket_interface(mesh_socket::to_receiver);
    set_sender_socket_page_size(sender_socket, handshake_page_size);

    // Only one downstream in this op
    sender_downstream_encoding downstream_enc = get_downstream_encoding(sender_socket, 0);
    fabric_set_unicast_route(data_packet_header_addr, downstream_enc);

    const uint32_t handshake_base_addr = local_mem::detail::AddressAccess::address(handshake.local_mem());
    const uint32_t advertise_stage_addr = handshake_base_addr + handshake_page_size;

    {
        const auto lock = handshake.scoped_lock(0, handshake.size());
        // Clear the valid flag before advertising so we never observe a stale completion.
        handshake[DEST_VALID_OFFSET / sizeof(uint32_t)] = 0;
        // Stage the address the receiver should write its dest-info struct back to.
        handshake[handshake_page_size / sizeof(uint32_t)] = handshake_base_addr;
    }

    //////////////////////////////////////////////////
    // STEP 1: advertise the handshake-buffer address over the socket
    //////////////////////////////////////////////////
    {
        socket_reserve_pages(sender_socket, 1);
        uint64_t advertise_dst_addr = UnicastEndpoint{}.get_noc_unicast_addr(
            downstream_enc.d2d.downstream_noc_x,
            downstream_enc.d2d.downstream_noc_y,
            sender_socket.downstream_fifo_addr + sender_socket.write_ptr,
            noc_index);
        fabric_write_page(
            fabric_connection, data_packet_header_addr, advertise_stage_addr, advertise_dst_addr, handshake_page_size);
        socket_push_pages(sender_socket, 1);
        fabric_socket_notify_receiver(sender_socket, fabric_connection, socket_packet_header_addr);
    }

    //////////////////////////////////////////////////
    // STEP 2: wait for the receiver to write back the destination tensor info
    //////////////////////////////////////////////////
    uint32_t output_base_addr = 0;
    for (bool dest_valid = false; !dest_valid;) {
        invalidate_l1_cache();
        // A new lock per poll, so that each one reads what the receiver has written.
        const auto lock = handshake.scoped_lock(0, handshake_page_size / sizeof(uint32_t));
        dest_valid = handshake[DEST_VALID_OFFSET / sizeof(uint32_t)] != 0;
        if (dest_valid) {
            output_base_addr = handshake[DEST_OUTPUT_ADDR_OFFSET / sizeof(uint32_t)];
        }
    }

    // The receiver's output tensor has the input's layout, at the address the receiver sent.
    const auto input = TensorAccessor(tensor::input);
    using OutputAccessor = std::remove_const_t<decltype(input)>;
    const OutputAccessor output(typename OutputAccessor::DSpec{}, output_base_addr, output_page_size);

    //////////////////////////////////////////////////
    // STEP 3: stream pages directly into the receiver's output tensor
    //////////////////////////////////////////////////
    if constexpr (enable_bank_packing) {
        // Pages whose indices differ by num_banks share a bank at consecutive slots, so they are
        // contiguous on the receiver too and one packet covering {p, p + num_banks, ...} lands at the
        // head page's noc address. The reader hands over one entry per super-block of
        // (num_banks * num_pages_per_packet) pages, bank b at region [b * bank_region_bytes]; this
        // iteration mirrors the reader exactly so the two stay in sync.
        constexpr uint32_t super_block_pages = num_banks * num_pages_per_packet;
        constexpr uint32_t bank_region_bytes = num_pages_per_packet * output_page_size;
        const uint32_t end_page = page_start_offset + num_pages;
        for (uint32_t sb_base = page_start_offset; sb_base < end_page; sb_base += super_block_pages) {
            data.wait_front(1);
            const uint32_t l1_base = data.get_read_ptr();
            for (uint32_t b = 0; b < num_banks; ++b) {
                const uint32_t head = sb_base + b;
                if (head >= end_page) {
                    break;  // remaining banks in this super-block have no pages
                }
                uint32_t count = 0;
                for (uint32_t pp = head; count < num_pages_per_packet && pp < end_page; pp += num_banks) {
                    ++count;
                }
                fabric_write_page(
                    fabric_connection,
                    data_packet_header_addr,
                    l1_base + b * bank_region_bytes,
                    output.get_noc_addr(head),
                    count * output_page_size);
            }
            data.pop_front(1);
        }
    } else if constexpr (num_pages_per_packet > 0) {
        // Small pages: each entry holds num_pages_per_packet whole pages at socket_page_size stride.
        uint32_t page_index = page_start_offset;
        for (uint32_t i = 0; i < num_whole_packets; ++i) {
            data.wait_front(1);
            uint32_t l1_read_addr = data.get_read_ptr();
            for (uint32_t j = 0; j < num_pages_per_packet; ++j) {
                uint64_t out_noc_addr = output.get_noc_addr(page_index);
                fabric_write_page(
                    fabric_connection, data_packet_header_addr, l1_read_addr, out_noc_addr, output_page_size);
                l1_read_addr += socket_page_size;
                page_index++;
            }
            data.pop_front(1);
        }

        if (num_pages_remainder > 0) {
            data.wait_front(1);
            uint32_t l1_read_addr = data.get_read_ptr();
            for (uint32_t j = 0; j < num_pages_remainder; ++j) {
                uint64_t out_noc_addr = output.get_noc_addr(page_index);
                fabric_write_page(
                    fabric_connection, data_packet_header_addr, l1_read_addr, out_noc_addr, output_page_size);
                l1_read_addr += socket_page_size;
                page_index++;
            }
            data.pop_front(1);
        }
    } else {
        // Large pages: each output page spans multiple fabric packets (one entry per packet).
        uint32_t page_index = page_start_offset;
        for (uint32_t i = 0; i < num_pages; ++i) {
            uint64_t out_noc_addr = output.get_noc_addr(page_index);
            for (uint32_t j = 0; j < num_whole_packets_per_page; ++j) {
                data.wait_front(1);
                uint32_t l1_read_addr = data.get_read_ptr();
                fabric_write_page(
                    fabric_connection, data_packet_header_addr, l1_read_addr, out_noc_addr, whole_packet_size);
                data.pop_front(1);
                out_noc_addr += whole_packet_size;
            }
            if constexpr (partial_packet_size > 0) {
                data.wait_front(1);
                uint32_t l1_read_addr = data.get_read_ptr();
                fabric_write_page(
                    fabric_connection, data_packet_header_addr, l1_read_addr, out_noc_addr, partial_packet_size);
                data.pop_front(1);
            }
            page_index++;
        }
    }

    //////////////////////////////////////////////////
    // STEP 4: push a single completion page onto the socket
    //////////////////////////////////////////////////
    socket_reserve_pages(sender_socket, 1);
    socket_push_pages(sender_socket, 1);
    fabric_socket_notify_receiver(sender_socket, fabric_connection, socket_packet_header_addr);

    update_socket_config(sender_socket);
    fabric_connection.close();
}
