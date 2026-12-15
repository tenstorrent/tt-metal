// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/circular_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "cpp/ttnn/operations/data_movement/common/kernels/common.hpp"
#include "ttnn/cpp/ttnn/operations/point_to_point/device/kernels/common.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/common/kernels/moe_utils.hpp"

#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_sync_utils.hpp"
#include "cpp/ttnn/operations/ccl/ccl_host_types.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include <cstdint>
#include <utility>
#include "tt_metal/fabric/hw/inc/linear/api.h"

using tt::data_movement::common::round_up;
using tt::data_movement::common::tt_memmove;

void kernel_main() {
    constexpr uint32_t fabric_ct_idx = get_compile_time_arg_val(0);
    constexpr uint32_t cb_id_l = get_compile_time_arg_val(1);
    constexpr uint32_t cb_id_s = get_compile_time_arg_val(2);
    constexpr uint32_t cb_id_m = get_compile_time_arg_val(3);
    constexpr uint32_t packet_header_cb_id = get_compile_time_arg_val(4);
    constexpr uint32_t packet_cb_id = get_compile_time_arg_val(5);
    constexpr uint32_t alignment = get_compile_time_arg_val(6);
    constexpr uint32_t input_num_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t page_size_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t payload_size_bytes = get_compile_time_arg_val(9);

    constexpr size_t packet_header_size_bytes = sizeof(PACKET_HEADER_TYPE);

    constexpr uint8_t fabric_mux_num_buffers_per_channel = get_compile_time_arg_val(fabric_ct_idx);
    constexpr size_t fabric_mux_channel_buffer_size_bytes = get_compile_time_arg_val(fabric_ct_idx + 1);
    // The mux sits in program-local L1: its addresses here and in the runtime args are offsets from the map
    // address it publishes in semaphore fabric_mux_l1_base_semaphore_id.
    constexpr uint32_t fabric_mux_l1_base_semaphore_id = get_compile_time_arg_val(fabric_ct_idx + 2);
    constexpr size_t fabric_mux_termination_signal_offset = get_compile_time_arg_val(fabric_ct_idx + 3);
    constexpr uint32_t num_mux_clients = get_compile_time_arg_val(fabric_ct_idx + 4);

    size_t arg_idx = 0;
    const uint32_t receiver_base_address = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t receive_semaphore_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t core_noc_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t core_noc_y = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t dst_num_hops = 1;
    const uint32_t aligned_page_size_bytes = round_up(page_size_bytes, alignment);

    const bool is_termination_master = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t fabric_mux_x = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t fabric_mux_y = get_arg_val<uint32_t>(arg_idx++);
    const size_t fabric_mux_channel_base_offset = get_arg_val<uint32_t>(arg_idx++);
    const size_t fabric_mux_connection_info_offset = get_arg_val<uint32_t>(arg_idx++);
    const size_t fabric_mux_connection_handshake_offset = get_arg_val<uint32_t>(arg_idx++);
    const size_t fabric_mux_flow_control_offset = get_arg_val<uint32_t>(arg_idx++);
    const size_t fabric_mux_buffer_index_offset = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t fabric_mux_channel_id = get_arg_val<uint32_t>(arg_idx++);

    uint32_t termination_sync_id = get_arg_val<uint32_t>(arg_idx++);
    uint32_t local_fabric_mux_status_address = get_semaphore(get_arg_val<uint32_t>(arg_idx++));
    uint32_t local_flow_control_address = get_semaphore(get_arg_val<uint32_t>(arg_idx++));
    uint32_t local_teardown_address = get_semaphore(get_arg_val<uint32_t>(arg_idx++));
    uint32_t local_buffer_index_address = get_semaphore(get_arg_val<uint32_t>(arg_idx++));

    uint32_t termination_master_noc_x = get_arg_val<uint32_t>(arg_idx++);
    uint32_t termination_master_noc_y = get_arg_val<uint32_t>(arg_idx++);

    Noc noc;

    // device 2 writer receives data from compute kernel and sends it to device 1

    tt::tt_fabric::WorkerToFabricMuxSender<fabric_mux_num_buffers_per_channel>* mux_connection_handle;
    tt::tt_fabric::WorkerToFabricMuxSender<fabric_mux_num_buffers_per_channel> mux_connection;

    uint32_t fabric_mux_l1_base = 0;
    // Waits for the mux to be ready to accept connections.
    mux_connection = tt::tt_fabric::build_connection_to_program_local_fabric_mux<fabric_mux_num_buffers_per_channel>(
        fabric_mux_x,
        fabric_mux_y,
        fabric_mux_channel_id,
        fabric_mux_num_buffers_per_channel,
        fabric_mux_channel_buffer_size_bytes,
        fabric_mux_l1_base_semaphore_id,
        fabric_mux_channel_base_offset,
        fabric_mux_connection_info_offset,
        fabric_mux_connection_handshake_offset,
        fabric_mux_flow_control_offset,
        fabric_mux_buffer_index_offset,
        local_flow_control_address,
        local_teardown_address,
        local_buffer_index_address,
        local_fabric_mux_status_address,
        fabric_mux_l1_base);
    mux_connection_handle = &mux_connection;

    tt::tt_fabric::fabric_client_connect(*mux_connection_handle);

    CircularBuffer cb_l(cb_id_l);
    CircularBuffer cb_s(cb_id_s);
    CircularBuffer cb_m(cb_id_m);
    CircularBuffer packet_header_cb(packet_header_cb_id);
    CircularBuffer packet_cb(packet_cb_id);

    // set up packet header buffer
    packet_header_cb.reserve_back(1);
    uint32_t packet_header_addr = packet_header_cb.get_write_ptr();
    packet_header_cb.push_back(1);

    auto* packet_header_ptr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(packet_header_addr);
    fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)packet_header_ptr, dst_num_hops);

    const uint32_t new_payload_size_bytes =
        payload_size_bytes + 2 * aligned_page_size_bytes;  // add the extra size for s and m

    packet_cb.reserve_back(1);
    const uint32_t packet_base_addr = packet_cb.get_write_ptr();

    uint32_t packet_idx = 0;
    //  wait for receiver to signal it is ready
    auto local_semaphore_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(receive_semaphore_addr);
    noc_semaphore_wait_min(local_semaphore_ptr, 1);
    noc_semaphore_set(local_semaphore_ptr, 0);
    cb_l.wait_front(input_num_tiles);
    uint32_t src_page_base_addr = cb_l.get_read_ptr();
    tt_memmove<true, false, false, 0>(noc, packet_base_addr, src_page_base_addr, payload_size_bytes);
    cb_l.pop_front(input_num_tiles);

    cb_s.wait_front(1);
    const uint32_t src_page_base_addr_s = cb_s.get_read_ptr();
    tt_memmove<true, false, false, 0>(
        noc, packet_base_addr + payload_size_bytes, src_page_base_addr_s, aligned_page_size_bytes);
    cb_s.pop_front(1);

    cb_m.wait_front(1);
    const uint32_t src_page_base_addr_m = cb_m.get_read_ptr();
    tt_memmove<true, false, false, 0>(
        noc,
        packet_base_addr + payload_size_bytes + aligned_page_size_bytes,
        src_page_base_addr_m,
        aligned_page_size_bytes);
    cb_m.pop_front(1);
    packet_cb.push_back(1);

    // Device 2.0 migration: legacy primitive retained: precomposed uint64_t NoC addresses for the fabric packet
    // header (the intermediate tensor's shard on the receiving device, and a GlobalSemaphore address).
    const uint64_t dst_noc_addr = get_noc_addr(core_noc_x, core_noc_y, receiver_base_address);
    const uint64_t receive_sem_noc_addr = get_noc_addr(core_noc_x, core_noc_y, receive_semaphore_addr);

    // Use fused packet API to send data + semaphore increment in a single packet
    packet_header_ptr->to_noc_fused_unicast_write_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc_addr, receive_sem_noc_addr, 1, true},
        align(new_payload_size_bytes, alignment));

    mux_connection.wait_for_empty_write_slot();
    mux_connection.send_payload_without_header_non_blocking_from_address(packet_base_addr, new_payload_size_bytes);
    mux_connection.send_payload_flush_blocking_from_address((uint32_t)packet_header_ptr, sizeof(PACKET_HEADER_TYPE));

    tt::tt_fabric::fabric_client_disconnect(*mux_connection_handle);
    if (is_termination_master) {
        Semaphore<> termination_sync(termination_sync_id);
        termination_sync.wait(num_mux_clients - 1);
        tt::tt_fabric::fabric_endpoint_terminate(
            fabric_mux_x, fabric_mux_y, fabric_mux_l1_base + fabric_mux_termination_signal_offset);
    } else {
        Semaphore<> termination_sync(termination_sync_id);
        termination_sync.up(noc, termination_master_noc_x, termination_master_noc_y, 1);
        noc.async_atomic_barrier();
    }
}
