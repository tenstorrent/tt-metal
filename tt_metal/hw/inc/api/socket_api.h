// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "internal/circular_buffer_interface.h"
#include "api/debug/assert.h"
#include "noc_parameters.h"
#include "internal/risc_attribs.h"
#include "hostdev/socket.h"
#include "api/alignment.h"
#include "api/dataflow/host_device_socket_binding_token.h"
#include "api/dataflow/mesh_socket_binding_token.h"

#ifndef COMPILE_FOR_TRISC
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"

static_assert(offsetof(receiver_socket_md, bytes_sent) % L1_ALIGNMENT == 0);

template <typename T>
constexpr bool always_false = false;

template <typename SocketT>
void fabric_set_unicast_route(volatile tt_l1_ptr PACKET_HEADER_TYPE* fabric_header_addr, const SocketT& socket) {
    // Communication over fabric only works for D2D sockets
    if constexpr (std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::HybridMeshPacketHeader>) {
        if constexpr (std::is_same_v<SocketT, sender_downstream_encoding>) {
            fabric_set_unicast_route(fabric_header_addr, socket.d2d.downstream_chip_id, socket.d2d.downstream_mesh_id);
        } else if constexpr (std::is_same_v<SocketT, SocketReceiverInterface>) {
            ASSERT(socket.is_h2d == 0);
            fabric_set_unicast_route(fabric_header_addr, socket.d2d.upstream_chip_id, socket.d2d.upstream_mesh_id);
        } else {
            static_assert(always_false<SocketT>, "Unsupported socket type passed to set_fabric_unicast_route");
        }
    } else {
        if constexpr (std::is_same_v<SocketT, sender_downstream_encoding>) {
            fabric_set_unicast_route<false>((LowLatencyPacketHeader*)fabric_header_addr, socket.d2d.downstream_chip_id);
        } else if constexpr (std::is_same_v<SocketT, SocketReceiverInterface>) {
            ASSERT(socket.is_h2d == 0);
            fabric_set_unicast_route<false>((LowLatencyPacketHeader*)fabric_header_addr, socket.d2d.upstream_chip_id);
        } else {
            static_assert(always_false<SocketT>, "Unsupported socket type passed to fabric_set_unicast_route");
        }
    }
}
#endif

constexpr uint32_t sender_socket_md_size_bytes = align(sizeof(sender_socket_md), L1_ALIGNMENT);
constexpr uint32_t bytes_acked_size_bytes = align(sizeof(uint32_t), L1_ALIGNMENT);
constexpr uint32_t downstream_encoding_size_bytes = align(sizeof(sender_downstream_encoding), L1_ALIGNMENT);

SocketSenderInterface create_sender_socket_interface(uint32_t config_addr) {
    tt_l1_ptr sender_socket_md* socket_config = reinterpret_cast<tt_l1_ptr sender_socket_md*>(config_addr);
    SocketSenderInterface socket;
    socket.config_addr = config_addr;
    socket.write_ptr = socket_config->write_ptr;
    socket.bytes_sent = socket_config->bytes_sent;
    socket.bytes_acked_base_addr = config_addr + sender_socket_md_size_bytes;
    socket.num_downstreams = socket_config->num_downstreams;
    socket.downstream_fifo_total_size = socket_config->downstream_fifo_total_size;
    socket.downstream_fifo_addr = socket_config->downstream_fifo_addr;
    socket.downstream_bytes_sent_addr = socket_config->downstream_bytes_sent_addr;
    socket.is_d2h = socket_config->is_d2h;
    if (socket.is_d2h) {
        volatile tt_l1_ptr d2h_sender_socket_md* d2h_socket_config =
            reinterpret_cast<volatile tt_l1_ptr d2h_sender_socket_md*>(
                config_addr + sender_socket_md_size_bytes + bytes_acked_size_bytes);
        socket.d2h.bytes_sent_addr_hi = d2h_socket_config->bytes_sent_addr_hi;
        socket.d2h.data_addr_hi = d2h_socket_config->data_addr_hi;
        socket.d2h.pcie_xy_enc = d2h_socket_config->pcie_xy_enc;
    } else {
        socket.d2d.downstream_enc_base_addr =
            config_addr + sender_socket_md_size_bytes + socket_config->num_downstreams * bytes_acked_size_bytes;
    }
    return socket;
}

sender_downstream_encoding get_downstream_encoding(const SocketSenderInterface& socket, uint32_t downstream_id) {
    if (socket.is_d2h) {
        return sender_downstream_encoding{
            .d2h = {
                .bytes_sent_addr_hi = socket.d2h.bytes_sent_addr_hi,
                .data_addr_hi = socket.d2h.data_addr_hi,
                .pcie_xy_enc = socket.d2h.pcie_xy_enc,
            }};
    }
    // Write to risc from L1
    tt_l1_ptr sender_downstream_encoding* downstream_enc = reinterpret_cast<tt_l1_ptr sender_downstream_encoding*>(
        socket.d2d.downstream_enc_base_addr + downstream_id * downstream_encoding_size_bytes);

    return sender_downstream_encoding{
        .d2d = {
            .downstream_mesh_id = downstream_enc->d2d.downstream_mesh_id,
            .downstream_chip_id = downstream_enc->d2d.downstream_chip_id,
            .downstream_noc_y = downstream_enc->d2d.downstream_noc_y,
            .downstream_noc_x = downstream_enc->d2d.downstream_noc_x,
        }};
}

void set_sender_socket_page_size(SocketSenderInterface& socket, uint32_t page_size) {
    // TODO: DRAM
    ASSERT(page_size % L1_ALIGNMENT == 0);
    uint32_t fifo_total_size = socket.downstream_fifo_total_size;
    ASSERT(page_size <= fifo_total_size);
    // write_ptr is a relative offset from downstream_fifo_addr, range [0, fifo_total_size)
    uint32_t& write_ptr = socket.write_ptr;
    uint32_t next_write_ptr = align(write_ptr, page_size);
    uint32_t fifo_page_aligned_size = fifo_total_size - fifo_total_size % page_size;
    if (next_write_ptr >= fifo_page_aligned_size) {
        socket.bytes_sent += fifo_total_size - next_write_ptr;
        next_write_ptr = 0;
    }
    write_ptr = next_write_ptr;
    socket.page_size = page_size;
    socket.downstream_fifo_curr_size = fifo_page_aligned_size;
}

void socket_reserve_pages(const SocketSenderInterface& socket, uint32_t num_pages) {
    uint32_t num_bytes = num_pages * socket.page_size;
    volatile tt_l1_ptr uint32_t* bytes_acked_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(socket.bytes_acked_base_addr);
    uint32_t bytes_acked_end = socket.bytes_acked_base_addr + socket.num_downstreams * bytes_acked_size_bytes;
    while (reinterpret_cast<uint32_t>(bytes_acked_ptr) < bytes_acked_end) {
        uint32_t bytes_free;
        do {
            invalidate_l1_cache();
            // bytes_acked will never be ahead of bytes_sent, so this is safe
            bytes_free = socket.downstream_fifo_total_size - (socket.bytes_sent - *bytes_acked_ptr);
        } while (bytes_free < num_bytes);
        bytes_acked_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            reinterpret_cast<uint32_t>(bytes_acked_ptr) + bytes_acked_size_bytes);
    }
}

void socket_push_pages(SocketSenderInterface& socket, uint32_t num_pages) {
    uint32_t num_bytes = num_pages * socket.page_size;
    ASSERT(num_bytes <= socket.downstream_fifo_curr_size);
    // write_ptr is a relative offset from downstream_fifo_addr, range [0, fifo_total_size)
    if (socket.write_ptr + num_bytes >= socket.downstream_fifo_curr_size) {
        socket.write_ptr = socket.write_ptr + num_bytes - socket.downstream_fifo_curr_size;
        socket.bytes_sent += num_bytes + socket.downstream_fifo_total_size - socket.downstream_fifo_curr_size;
    } else {
        socket.write_ptr += num_bytes;
        socket.bytes_sent += num_bytes;
    }
}

#ifndef COMPILE_FOR_TRISC
void socket_notify_receiver(const SocketSenderInterface& socket, uint8_t noc = noc_index) {
    // TODO: Store noc encoding in struct?
    if (socket.is_d2h) {
        volatile tt_l1_ptr sender_socket_md* socket_config =
            reinterpret_cast<volatile tt_l1_ptr sender_socket_md*>(socket.config_addr);
        socket_config->bytes_sent = socket.bytes_sent;
        uint32_t local_bytes_sent_addr = socket.config_addr;
        uint64_t bytes_sent_pcie_addr = (static_cast<uint64_t>(socket.d2h.bytes_sent_addr_hi) << 32) |
                                        (static_cast<uint64_t>(socket.downstream_bytes_sent_addr));
        // noc_write_init_state() rewrites NOC_CTRL without waiting for the command buffer. If the caller's last
        // write (e.g. socket data to the same PCIe target) is still leaving it, on WH that write lands but its ack
        // is lost, and the caller's next write barrier never returns. Let the command buffer drain first.
        while (!noc_cmd_buf_ready(noc, write_cmd_buf)) {
        }
        noc_write_init_state<write_cmd_buf>(noc, NOC_UNICAST_WRITE_VC);
        noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(
            noc, local_bytes_sent_addr, socket.d2h.pcie_xy_enc, bytes_sent_pcie_addr, 4, 1);
        // The wide with_state form writes NOC_RET_ADDR_MID from the full 64 bit address, and plain writes
        // do not program it, so an ordinary write on write_cmd_buf after this would be routed to host
        // memory. Put the routing back.
        noc_async_write_clear_pcie_state(noc, write_cmd_buf);
    } else {
        for (uint32_t i = 0; i < socket.num_downstreams; i++) {
            sender_downstream_encoding downstream_enc = get_downstream_encoding(socket, i);
            auto downstream_bytes_sent_noc_addr = get_noc_addr(
                downstream_enc.d2d.downstream_noc_x,
                downstream_enc.d2d.downstream_noc_y,
                socket.downstream_bytes_sent_addr,
                noc);
            noc_inline_dw_write(downstream_bytes_sent_noc_addr, socket.bytes_sent, 0xF, noc);
        }
    }
}

void fabric_socket_notify_receiver(
    const SocketSenderInterface& socket,
    tt::tt_fabric::WorkerToFabricEdmSender& fabric_connection,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* fabric_header_addr) {
    for (uint32_t i = 0; i < socket.num_downstreams; i++) {
        sender_downstream_encoding downstream_enc = get_downstream_encoding(socket, i);
        auto downstream_bytes_sent_noc_addr = get_noc_addr(
            downstream_enc.d2d.downstream_noc_x,
            downstream_enc.d2d.downstream_noc_y,
            socket.downstream_bytes_sent_addr);
        fabric_set_unicast_route(fabric_header_addr, downstream_enc);
        fabric_header_addr->to_noc_unicast_inline_write(
            NocUnicastInlineWriteCommandHeader{downstream_bytes_sent_noc_addr, socket.bytes_sent});
        fabric_connection.wait_for_empty_write_slot();
        fabric_connection.send_payload_flush_blocking_from_address(
            (uint32_t)fabric_header_addr, sizeof(PACKET_HEADER_TYPE));
    }
}
#endif

void socket_barrier(const SocketSenderInterface& socket) {
    volatile tt_l1_ptr uint32_t* bytes_acked_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(socket.bytes_acked_base_addr);
    uint32_t bytes_acked_end = socket.bytes_acked_base_addr + socket.num_downstreams * bytes_acked_size_bytes;
    while (reinterpret_cast<uint32_t>(bytes_acked_ptr) < bytes_acked_end) {
        do {
            invalidate_l1_cache();
        } while (socket.bytes_sent != *bytes_acked_ptr);
        bytes_acked_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            reinterpret_cast<uint32_t>(bytes_acked_ptr) + bytes_acked_size_bytes);
    }
}

void update_socket_config(const SocketSenderInterface& socket) {
    volatile tt_l1_ptr sender_socket_md* socket_config =
        reinterpret_cast<volatile tt_l1_ptr sender_socket_md*>(socket.config_addr);
    socket_config->bytes_sent = socket.bytes_sent;
    socket_config->write_ptr = socket.write_ptr;
}

SocketReceiverInterface create_receiver_socket_interface(uint32_t config_addr) {
    SocketReceiverInterface socket;
#if !(defined TRISC_PACK || defined TRISC_MATH)
    tt_l1_ptr receiver_socket_md* socket_config = reinterpret_cast<tt_l1_ptr receiver_socket_md*>(config_addr);
    socket.config_addr = config_addr;
    socket.read_ptr = socket_config->read_ptr;
    socket.bytes_acked = socket_config->bytes_acked;
    socket.bytes_sent_addr = config_addr + offsetof(receiver_socket_md, bytes_sent);
    socket.fifo_addr = socket_config->fifo_addr;
    socket.fifo_total_size = socket_config->fifo_total_size;
    socket.is_h2d = socket_config->is_h2d;
    if (socket.is_h2d) {
        socket.h2d.bytes_acked_addr_lo = socket_config->h2d.bytes_acked_addr_lo;
        socket.h2d.bytes_acked_addr_hi = socket_config->h2d.bytes_acked_addr_hi;
        socket.h2d.data_addr_lo = socket_config->h2d.data_addr_lo;
        socket.h2d.data_addr_hi = socket_config->h2d.data_addr_hi;
        socket.h2d.pcie_xy_enc = socket_config->h2d.pcie_xy_enc;
    } else {
        socket.d2d.upstream_mesh_id = socket_config->d2d.upstream_mesh_id;
        socket.d2d.upstream_chip_id = socket_config->d2d.upstream_chip_id;
        socket.d2d.upstream_noc_y = socket_config->d2d.upstream_noc_y;
        socket.d2d.upstream_noc_x = socket_config->d2d.upstream_noc_x;
        socket.d2d.upstream_bytes_acked_addr = socket_config->d2d.upstream_bytes_acked_addr;
    }
#endif
    return socket;
}

#ifndef COMPILE_FOR_TRISC
// Builds the sender interface of the MeshSocket bound as `token` (Metal 2.0 kernels).
// precondition: the MeshSocket supplied for the binding is a sender socket.
SocketSenderInterface create_sender_socket_interface(const MeshSocketBindingToken& token) {
    return create_sender_socket_interface(get_common_arg_val<uint32_t>(token.crta_word_));
}

// Builds the receiver interface of the MeshSocket bound as `token` (Metal 2.0 kernels).
// precondition: the MeshSocket supplied for the binding is a receiver socket.
SocketReceiverInterface create_receiver_socket_interface(const MeshSocketBindingToken& token) {
    return create_receiver_socket_interface(get_common_arg_val<uint32_t>(token.crta_word_));
}

// Builds the sender interface of the host-device socket bound as `token` (Metal 2.0 kernels).
// precondition: the socket supplied for the binding is a D2HSocket.
SocketSenderInterface create_sender_socket_interface(const HostDeviceSocketBindingToken& token) {
    return create_sender_socket_interface(get_common_arg_val<uint32_t>(token.crta_word_));
}

// Builds the receiver interface of the host-device socket bound as `token` (Metal 2.0 kernels).
// precondition: the socket supplied for the binding is an H2DSocket.
SocketReceiverInterface create_receiver_socket_interface(const HostDeviceSocketBindingToken& token) {
    return create_receiver_socket_interface(get_common_arg_val<uint32_t>(token.crta_word_));
}
#endif

void set_receiver_socket_page_size(SocketReceiverInterface& socket, uint32_t page_size) {
#if !(defined TRISC_PACK || defined TRISC_MATH)
    uint32_t fifo_start_addr = socket.fifo_addr;
    uint32_t fifo_total_size = socket.fifo_total_size;
    ASSERT(page_size <= fifo_total_size);
    uint32_t& fifo_rd_ptr = socket.read_ptr;
    uint32_t next_fifo_rd_ptr = fifo_start_addr + align(fifo_rd_ptr - fifo_start_addr, page_size);
    uint32_t fifo_page_aligned_size = fifo_total_size - fifo_total_size % page_size;
    uint32_t fifo_limit_page_aligned = fifo_start_addr + fifo_page_aligned_size;
    if (next_fifo_rd_ptr >= fifo_limit_page_aligned) {
        uint32_t bytes_adjustment = fifo_start_addr + fifo_total_size - next_fifo_rd_ptr;
        volatile tt_l1_ptr uint32_t* bytes_sent_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(socket.bytes_sent_addr);
        uint32_t bytes_recv;
        do {
            invalidate_l1_cache();
            bytes_recv = *bytes_sent_ptr - socket.bytes_acked;
        } while (bytes_recv < bytes_adjustment);
        socket.bytes_acked += bytes_adjustment;
        next_fifo_rd_ptr = fifo_start_addr;
    }
    fifo_rd_ptr = next_fifo_rd_ptr;
    socket.page_size = page_size;
    socket.fifo_curr_size = fifo_page_aligned_size;
#endif
}

bool socket_wait_for_pages(
    const SocketReceiverInterface& socket, uint32_t num_pages, uint32_t early_exit_iter_count = 0) {
#if !(defined TRISC_PACK || defined TRISC_MATH)
    uint32_t num_bytes = num_pages * socket.page_size;
    ASSERT(num_bytes <= socket.fifo_curr_size);
    if (socket.read_ptr + num_bytes >= socket.fifo_curr_size + socket.fifo_addr) {
        num_bytes += socket.fifo_total_size - socket.fifo_curr_size;
    }
    volatile tt_l1_ptr uint32_t* bytes_sent_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(socket.bytes_sent_addr);
    uint32_t bytes_recv;
    uint32_t iter_count = 0;
    do {
        invalidate_l1_cache();
        bytes_recv = *bytes_sent_ptr - socket.bytes_acked;
        if (early_exit_iter_count && iter_count >= early_exit_iter_count) {
            return false;
        }
        iter_count++;
    } while (bytes_recv < num_bytes);
    return true;
#endif
    return true;
}

void socket_pop_pages(SocketReceiverInterface& socket, uint32_t num_pages) {
#if !(defined TRISC_PACK || defined TRISC_MATH)
    uint32_t num_bytes = num_pages * socket.page_size;
    ASSERT(num_bytes <= socket.fifo_curr_size);
    if (socket.read_ptr + num_bytes >= socket.fifo_curr_size + socket.fifo_addr) {
        socket.read_ptr = socket.read_ptr + num_bytes - socket.fifo_curr_size;
        socket.bytes_acked += num_bytes + socket.fifo_total_size - socket.fifo_curr_size;
    } else {
        socket.read_ptr += num_bytes;
        socket.bytes_acked += num_bytes;
    }
#endif
}

void assign_local_cb_to_socket(const SocketReceiverInterface& socket, uint32_t cb_id) {
#if !(defined TRISC_PACK || defined TRISC_MATH)
    LocalCBInterface& local_cb = get_local_cb_interface(cb_id);
    uint32_t fifo_size = socket.fifo_curr_size >> cb_addr_shift;
    uint32_t fifo_limit = (socket.fifo_addr >> cb_addr_shift) + fifo_size;
    uint32_t fifo_ptr = socket.read_ptr >> cb_addr_shift;
    ASSERT(fifo_size % local_cb.fifo_page_size == 0);
    uint32_t fifo_num_pages = fifo_size / local_cb.fifo_page_size;
    local_cb.fifo_limit = fifo_limit;
    local_cb.fifo_size = fifo_size;
    local_cb.fifo_num_pages = fifo_num_pages;
    local_cb.fifo_wr_ptr = fifo_ptr;
    local_cb.fifo_rd_ptr = fifo_ptr;
#endif
}

#ifndef COMPILE_FOR_TRISC

void fabric_socket_notify_sender(
    const SocketReceiverInterface& socket,
    tt::tt_fabric::WorkerToFabricEdmSender& fabric_connection,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* fabric_header_addr) {
    auto upstream_bytes_acked_noc_addr =
        get_noc_addr(socket.d2d.upstream_noc_x, socket.d2d.upstream_noc_y, socket.d2d.upstream_bytes_acked_addr);
    fabric_set_unicast_route(fabric_header_addr, socket);
    fabric_header_addr->to_noc_unicast_inline_write(
        NocUnicastInlineWriteCommandHeader{upstream_bytes_acked_noc_addr, socket.bytes_acked});
    fabric_connection.wait_for_empty_write_slot();
    fabric_connection.send_payload_flush_blocking_from_address(
        (uint32_t)fabric_header_addr, sizeof(PACKET_HEADER_TYPE));
}

// Stateful version: route and NOC address are pre-computed by the caller.
// Avoids redundant get_noc_addr and fabric_set_unicast_route calls in hot loops.
FORCE_INLINE void fabric_socket_notify_sender_stateful(
    const SocketReceiverInterface& socket,
    tt::tt_fabric::WorkerToFabricEdmSender& fabric_connection,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* fabric_header_addr,
    uint64_t upstream_bytes_acked_noc_addr) {
    fabric_header_addr->to_noc_unicast_inline_write(
        NocUnicastInlineWriteCommandHeader{upstream_bytes_acked_noc_addr, socket.bytes_acked});
    fabric_connection.wait_for_empty_write_slot();
    fabric_connection.send_payload_flush_blocking_from_address(
        (uint32_t)fabric_header_addr, sizeof(PACKET_HEADER_TYPE));
}

void socket_notify_sender(const SocketReceiverInterface& socket, uint8_t noc = noc_index) {
    if (socket.is_h2d) {
        volatile tt_l1_ptr receiver_socket_md* socket_config =
            reinterpret_cast<volatile tt_l1_ptr receiver_socket_md*>(socket.config_addr);
        socket_config->bytes_acked = socket.bytes_acked;
        uint32_t local_bytes_acked_addr = socket.config_addr + offsetof(receiver_socket_md, bytes_acked);
        uint64_t pcie_addr = (static_cast<uint64_t>(socket.h2d.bytes_acked_addr_hi) << 32) |
                             static_cast<uint64_t>(socket.h2d.bytes_acked_addr_lo);
        // noc_write_init_state() rewrites NOC_CTRL without waiting for the command buffer. If the caller's last
        // write (e.g. socket data to the same PCIe target) is still leaving it, on WH that write lands but its ack
        // is lost, and the caller's next write barrier never returns. Let the command buffer drain first.
        while (!noc_cmd_buf_ready(noc, write_cmd_buf)) {
        }
        noc_write_init_state<write_cmd_buf>(noc, NOC_UNICAST_WRITE_VC);
        noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(
            noc, local_bytes_acked_addr, socket.h2d.pcie_xy_enc, pcie_addr, sizeof(socket.bytes_acked));
        // See socket_notify_receiver: NOC_RET_ADDR_MID is left routed to PCIe otherwise.
        noc_async_write_clear_pcie_state(noc, write_cmd_buf);
    } else {
        auto upstream_bytes_acked_noc_addr =
            get_noc_addr(socket.d2d.upstream_noc_x, socket.d2d.upstream_noc_y, socket.d2d.upstream_bytes_acked_addr, noc);
        noc_inline_dw_write(upstream_bytes_acked_noc_addr, socket.bytes_acked, 0xF, noc);
    }
}

#endif

void update_socket_config(const SocketReceiverInterface& socket) {
    volatile tt_l1_ptr receiver_socket_md* socket_config =
        reinterpret_cast<volatile tt_l1_ptr receiver_socket_md*>(socket.config_addr);
    socket_config->bytes_acked = socket.bytes_acked;
    socket_config->read_ptr = socket.read_ptr;
}
