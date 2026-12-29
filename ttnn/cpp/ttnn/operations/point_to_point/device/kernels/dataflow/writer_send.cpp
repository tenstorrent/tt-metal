// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
// NOTE: A Metal 2.0 fork of this kernel lives beside it, as
// writer_send_metal2.cpp. Ops ported to Metal 2.0 bind the fork; this file serves
// the consumers still on the legacy API. Until the last of them migrates and
// this file is retired, changes here likely belong in the fork too.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "cpp/ttnn/operations/data_movement/common/kernels/common.hpp"
#include "../common.hpp"
#include "ttnn/operations/ccl/common/kernels/moe_utils.hpp"

using tt::data_movement::common::round_up;
using tt::data_movement::common::tt_memmove;

void kernel_main() {
    constexpr uint32_t sender_cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t packet_header_cb_id = get_compile_time_arg_val(1);
    constexpr uint32_t packet_cb_id = get_compile_time_arg_val(2);
    constexpr uint32_t alignment = get_compile_time_arg_val(3);
    constexpr auto dst_buffer_args = TensorAccessorArgs<4>();

    constexpr size_t packet_header_size_bytes = sizeof(PACKET_HEADER_TYPE);

    const uint32_t receiver_base_address = get_arg_val<uint32_t>(0);
    const auto page_idx_start = get_arg_val<uint32_t>(1);
    const auto page_idx_end = get_arg_val<uint32_t>(2);
    const uint8_t dst_num_hops = get_arg_val<uint32_t>(3);
    const auto page_size_bytes = get_arg_val<uint32_t>(4);
    const auto payload_size_bytes = get_arg_val<uint32_t>(5);
    const auto max_pages_per_packet = get_arg_val<uint32_t>(6);
    const auto page_segments = get_arg_val<uint32_t>(7);
    const uint32_t receive_semaphore_addr = get_arg_val<uint32_t>(8);
    const bool dst_is_forward = get_arg_val<uint32_t>(9);

    const uint32_t aligned_page_size_bytes = round_up(page_size_bytes, alignment);

    Noc noc;
    CircularBuffer sender_cb(sender_cb_id);
    CircularBuffer packet_header_cb(packet_header_cb_id);
    CircularBuffer packet_cb(packet_cb_id);

    // reusing the last arg for fabric setup, therefore index overlaps.
    size_t conn_arg_idx = 9;

    auto fabric_connection = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(conn_arg_idx);

    // set up packet header buffer
    packet_header_cb.reserve_back(1);
    uint32_t packet_header_addr = packet_header_cb.get_write_ptr();
    packet_header_cb.push_back(1);

    auto* packet_header_ptr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(packet_header_addr);
    fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)packet_header_ptr, dst_num_hops);

    // Each page of the intermediate buffer is one packet.
    const auto dst_buffer = TensorAccessor(dst_buffer_args, receiver_base_address);

    // working memory to hold coalesced packet
    packet_cb.reserve_back(1);
    const uint32_t packet_base_addr = packet_cb.get_write_ptr();
    packet_cb.push_back(1);

    // initial packet size
    uint32_t curr_pages_per_packet = std::min(max_pages_per_packet, page_idx_end - page_idx_start);
    uint32_t packet_idx = page_idx_start / max_pages_per_packet;

    // wait for receiver to signal it is ready
    // Device 2.0 migration: legacy primitive retained: receive_semaphore_addr is a GlobalSemaphore address.
    auto local_semaphore_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(receive_semaphore_addr);
    noc_semaphore_wait(local_semaphore_ptr, 1);
    // clean up semaphore – needs to be done before the sender side semaphore increment if we're reusing the semaphore
    // in subsequent program cache hits
    noc_semaphore_set(local_semaphore_ptr, 0);

    fabric_connection.open_finish();
    auto& connection_direction =
        tt::point_to_point::common::connection_direction_collection(dst_is_forward, fabric_connection);

    for (uint32_t page_idx = page_idx_start, packet_page_idx = 0; page_idx < page_idx_end; ++page_idx) {
        sender_cb.wait_front(1);
        const uint32_t src_page_base_addr = sender_cb.get_read_ptr();
        for (uint32_t page_segment_idx = 0; page_segment_idx < page_segments; ++page_segment_idx) {
            const uint32_t page_offset = page_segment_idx * payload_size_bytes;
            const uint32_t src_addr = src_page_base_addr + page_offset;
            const uint32_t transfer_size_bytes = std::min(page_size_bytes - page_offset, payload_size_bytes);

            // copy page to packet buffer with offset
            const uint32_t packet_addr = packet_base_addr + packet_page_idx * aligned_page_size_bytes;
            tt_memmove<false, false, false, 0>(noc, packet_addr, src_addr, transfer_size_bytes);
            ++packet_page_idx;
            if (packet_page_idx >= curr_pages_per_packet) {
                tt::tt_fabric::linear::to_noc_unicast_write(
                    align(payload_size_bytes, alignment), packet_header_ptr, packet_idx, dst_buffer);
                // blocking+flush: drain the payload out of packet_base_addr before the next tt_memmove
                // reuses the single-slot packet_cb (the default overload leaves the source read in flight).
                perform_payload_send<true, true>(
                    connection_direction, packet_base_addr, payload_size_bytes, packet_header_ptr);

                // reset counters
                packet_page_idx = 0;
                curr_pages_per_packet = std::min(max_pages_per_packet, page_idx_end - page_idx - 1);

                ++packet_idx;
            }
        }
        sender_cb.pop_front(1);
    }

    packet_header_cb.reserve_back(1);
    const uint32_t sem_header_addr = packet_header_cb.get_write_ptr();
    packet_header_cb.push_back(1);

    // Device 2.0 migration: legacy primitive retained: precomposed uint64_t NoC address of a GlobalSemaphore, the
    // target of the fabric atomic increment below.
    const uint64_t receive_sem_noc_addr = get_noc_addr(receive_semaphore_addr);

    auto* sem_header_ptr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(sem_header_addr);
    fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)sem_header_ptr, dst_num_hops);
    sem_header_ptr->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{receive_sem_noc_addr, 1});

    connection_direction.wait_for_empty_write_slot();
    connection_direction.send_payload_flush_blocking_from_address((uint32_t)sem_header_ptr, packet_header_size_bytes);

    fabric_connection.close();
}
