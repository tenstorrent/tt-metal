// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/fabric_mux_binding_token.h"
#include "internal/dataflow/fabric_mux_binding_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux.hpp"
#include "internal/profiler/fabric_event_profiler.hpp"

namespace tt::tt_fabric {

using FabricEndpointStatus = EDMStatus;

template <uint8_t FABRIC_MUX_CHANNEL_NUM_BUFFERS = 0>
WorkerToFabricMuxSender<FABRIC_MUX_CHANNEL_NUM_BUFFERS> build_connection_to_fabric_endpoint(
    uint8_t fabric_mux_x,
    uint8_t fabric_mux_y,
    uint8_t fabric_mux_channel_id,
    uint8_t fabric_mux_num_buffers_per_channel,
    size_t fabric_mux_channel_buffer_size_bytes,
    size_t fabric_mux_channel_base_address,
    size_t fabric_mux_connection_info_address,
    size_t fabric_mux_connection_handshake_address,
    size_t fabric_mux_flow_control_address,
    size_t fabric_mux_buffer_index_address,
    uint32_t local_flow_control_address,
    uint32_t local_teardown_address,
    uint32_t local_buffer_index_address,
    uint32_t direction = 0) {
    auto get_mux_channel_stream_id_from_channel_id = [](uint8_t fabric_mux_channel_id) -> uint32_t {
        return fabric_mux_channel_id;
    };
    auto local_flow_control_ptr = reinterpret_cast<volatile uint32_t* const>(local_flow_control_address);
    auto local_teardown_ptr = reinterpret_cast<volatile uint32_t* const>(local_teardown_address);

    auto mux_channel_credits_stream_id = get_mux_channel_stream_id_from_channel_id(fabric_mux_channel_id);
    return WorkerToFabricMuxSender<FABRIC_MUX_CHANNEL_NUM_BUFFERS>(
        true, /* ignored, connected_to_persistent_fabric */
        fabric_mux_x,
        fabric_mux_y,
        fabric_mux_channel_base_address,
        fabric_mux_num_buffers_per_channel,
        fabric_mux_connection_handshake_address,
        fabric_mux_connection_info_address,
        fabric_mux_channel_buffer_size_bytes,
        fabric_mux_buffer_index_address,
        local_flow_control_ptr,
        local_teardown_ptr,
        local_buffer_index_address,
        mux_channel_credits_stream_id,
        StreamId{0},  // my stream id -- As a sender I currently do NOT get acks over stream regs
        write_reg_cmd_buf,
        write_at_cmd_buf);
}

FORCE_INLINE void wait_for_fabric_endpoint_ready(
    uint8_t fabric_ep_x,
    uint8_t fabric_ep_y,
    size_t fabric_ep_status_address,
    uint32_t local_fabric_ep_status_address) {
    uint64_t noc_addr = get_noc_addr(fabric_ep_x, fabric_ep_y, fabric_ep_status_address);
    auto local_fabric_ep_status_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local_fabric_ep_status_address);

    local_fabric_ep_status_ptr[0] = tt::tt_fabric::FabricEndpointStatus::TERMINATED;
    do {
        noc_async_read_one_packet(noc_addr, local_fabric_ep_status_address, 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
    } while (local_fabric_ep_status_ptr[0] != tt::tt_fabric::FabricEndpointStatus::READY_FOR_TRAFFIC);
}

// build_connection_to_fabric_endpoint for a mux in program-local L1 (FabricMuxConfig::place_in_program_local_l1),
// whose addresses from the host are offsets from the L1 address of its memory map. Waits until the mux is ready for
// traffic, in place of wait_for_fabric_endpoint_ready: the mux then publishes that address in semaphore
// fabric_mux_l1_base_semaphore_id (FabricMuxConfig::get_l1_base_semaphore_id(); a semaphore id has the same address on
// every core of the program). Stores the address in fabric_mux_l1_base; the termination signal's offset is from it
// too. local_scratch_address is a word of this core's L1 to read into.
template <uint8_t FABRIC_MUX_CHANNEL_NUM_BUFFERS = 0>
WorkerToFabricMuxSender<FABRIC_MUX_CHANNEL_NUM_BUFFERS> build_connection_to_program_local_fabric_mux(
    uint8_t fabric_mux_x,
    uint8_t fabric_mux_y,
    uint8_t fabric_mux_channel_id,
    uint8_t fabric_mux_num_buffers_per_channel,
    size_t fabric_mux_channel_buffer_size_bytes,
    uint32_t fabric_mux_l1_base_semaphore_id,
    size_t fabric_mux_channel_base_offset,
    size_t fabric_mux_connection_info_offset,
    size_t fabric_mux_connection_handshake_offset,
    size_t fabric_mux_flow_control_offset,
    size_t fabric_mux_buffer_index_offset,
    uint32_t local_flow_control_address,
    uint32_t local_teardown_address,
    uint32_t local_buffer_index_address,
    uint32_t local_scratch_address,
    uint32_t& fabric_mux_l1_base) {
    fabric_mux_l1_base = poll_fabric_mux_l1_base(
        fabric_mux_x, fabric_mux_y, fabric_mux_l1_base_semaphore_id, local_scratch_address, noc_index);
    return build_connection_to_fabric_endpoint<FABRIC_MUX_CHANNEL_NUM_BUFFERS>(
        fabric_mux_x,
        fabric_mux_y,
        fabric_mux_channel_id,
        fabric_mux_num_buffers_per_channel,
        fabric_mux_channel_buffer_size_bytes,
        fabric_mux_l1_base + fabric_mux_channel_base_offset,
        fabric_mux_l1_base + fabric_mux_connection_info_offset,
        fabric_mux_l1_base + fabric_mux_connection_handshake_offset,
        fabric_mux_l1_base + fabric_mux_flow_control_offset,
        fabric_mux_l1_base + fabric_mux_buffer_index_offset,
        local_flow_control_address,
        local_teardown_address,
        local_buffer_index_address);
}

template <uint8_t FABRIC_MUX_CHANNEL_NUM_BUFFERS = 0>
FORCE_INLINE void fabric_client_connect(WorkerToFabricMuxSender<FABRIC_MUX_CHANNEL_NUM_BUFFERS>& connection_handle) {
    connection_handle.template open<true>();
}

template <uint8_t FABRIC_MUX_CHANNEL_NUM_BUFFERS = 0>
FORCE_INLINE void fabric_client_connect_start(
    WorkerToFabricMuxSender<FABRIC_MUX_CHANNEL_NUM_BUFFERS>& connection_handle) {
    connection_handle.open_start();
}

template <uint8_t FABRIC_MUX_CHANNEL_NUM_BUFFERS = 0>
FORCE_INLINE void fabric_client_connect_finish(
    WorkerToFabricMuxSender<FABRIC_MUX_CHANNEL_NUM_BUFFERS>& connection_handle) {
    connection_handle.open_finish();
}

template <uint8_t FABRIC_MUX_CHANNEL_NUM_BUFFERS = 0>
FORCE_INLINE void fabric_client_disconnect(WorkerToFabricMuxSender<FABRIC_MUX_CHANNEL_NUM_BUFFERS>& connection_handle) {
    connection_handle.close();
}

FORCE_INLINE void fabric_endpoint_terminate(
    uint8_t fabric_ep_x,
    uint8_t fabric_ep_y,
    size_t fabric_ep_termination_signal_address,
    bool graceful_termination = true) {
    uint64_t noc_addr = get_noc_addr(fabric_ep_x, fabric_ep_y, fabric_ep_termination_signal_address);
    noc_inline_dw_write(
        noc_addr,
        graceful_termination ? tt::tt_fabric::TerminationSignal::GRACEFULLY_TERMINATE
                             : tt::tt_fabric::TerminationSignal::IMMEDIATELY_TERMINATE);
    noc_async_write_barrier();
}

// Builds a Mux sender using a binding token specified in KernelAdvancedOptions::FabricMuxBinding.
template <uint8_t FABRIC_MUX_CHANNEL_NUM_BUFFERS = 0>
WorkerToFabricMuxSender<FABRIC_MUX_CHANNEL_NUM_BUFFERS> build_connection_to_program_local_fabric_mux(
    FabricMuxV1BindingToken token) {
    const auto args = ::binding_details::fabric_mux_v1::get_args(token);
    uint32_t unused_fabric_mux_l1_base = 0;
    return build_connection_to_program_local_fabric_mux<FABRIC_MUX_CHANNEL_NUM_BUFFERS>(
        args.mux_noc_x,
        args.mux_noc_y,
        args.channel_id,
        args.num_buffers_per_client,
        args.channel_buffer_size_bytes,
        args.l1_base_semaphore_id,
        args.channel_base_offset,
        args.connection_info_offset,
        args.connection_handshake_offset,
        args.flow_control_offset,
        args.buffer_index_offset,
        args.local_flow_control_address,
        args.local_teardown_address,
        args.local_buffer_index_address,
        args.local_scratch_address,
        unused_fabric_mux_l1_base);
}

// Terminates the mux client of a Metal 2.0 fabric mux binding to a V1 mux. After this call, the kernel must not
// interact with the mux client. Failure to terminate the mux clients before kernel exit will put the runtime in an
// undefined state.
//
// Precondition: the mux client is not connected; call fabric_client_disconnect() first if it is.
//
// This is a synchronization call for the termination master: on the termination master, this call waits until every
// other client of the mux has ended.
FORCE_INLINE void fabric_endpoint_terminate(FabricMuxV1BindingToken token) {
    const auto args = ::binding_details::fabric_mux_v1::get_args(token);
    if (!args.is_termination_master) {
        noc_semaphore_inc(
            get_noc_addr(args.termination_master_noc_x, args.termination_master_noc_y, args.termination_count_address),
            1);
        noc_async_atomic_barrier();
        return;
    }
    noc_semaphore_wait(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.termination_count_address), args.num_clients - 1);
    const uint32_t fabric_mux_l1_base = poll_fabric_mux_l1_base(
        args.mux_noc_x, args.mux_noc_y, args.l1_base_semaphore_id, args.local_scratch_address, noc_index);
    noc_inline_dw_write(
        get_noc_addr(args.mux_noc_x, args.mux_noc_y, fabric_mux_l1_base + args.termination_signal_offset),
        tt::tt_fabric::TerminationSignal::GRACEFULLY_TERMINATE);
    noc_async_write_barrier();
}

// assumes packet header is correctly populated
template <uint8_t FABRIC_MUX_CHANNEL_NUM_BUFFERS = 0>
FORCE_INLINE void fabric_async_write(
    WorkerToFabricMuxSender<FABRIC_MUX_CHANNEL_NUM_BUFFERS>& connection_handle,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* packet_header,
    uint32_t source_payload_address,
    uint32_t packet_payload_size_bytes) {
    connection_handle.wait_for_empty_write_slot();
    RECORD_FABRIC_HEADER(packet_header);
    connection_handle.send_payload_without_header_non_blocking_from_address(
        source_payload_address, packet_payload_size_bytes);
    connection_handle.send_payload_flush_blocking_from_address((uint32_t)packet_header, sizeof(PACKET_HEADER_TYPE));
}

// assumes packet header is correctly populated
template <uint8_t FABRIC_MUX_CHANNEL_NUM_BUFFERS = 0>
FORCE_INLINE void fabric_atomic_inc(
    WorkerToFabricMuxSender<FABRIC_MUX_CHANNEL_NUM_BUFFERS>& connection_handle,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* packet_header) {
    connection_handle.wait_for_empty_write_slot();
    RECORD_FABRIC_HEADER(packet_header);
    connection_handle.send_payload_flush_non_blocking_from_address((uint32_t)packet_header, sizeof(PACKET_HEADER_TYPE));
}

}  // namespace tt::tt_fabric
