// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "cpp/ttnn/operations/data_movement/common/kernels/common.hpp"
#include "../common.hpp"
#include "ttnn/operations/ccl/common/kernels/moe_utils.hpp"

using tt::data_movement::common::round_up;
using tt::data_movement::common::tt_memmove;

void kernel_main() {
    constexpr uint32_t alignment = get_arg(args::alignment);

    constexpr size_t packet_header_size_bytes = sizeof(PACKET_HEADER_TYPE);

    const auto page_idx_start = get_arg(args::page_idx_start);
    const auto page_idx_end = get_arg(args::page_idx_end);
    const uint8_t dst_num_hops = get_arg(args::dst_num_hops);
    const auto page_size_bytes = get_arg(args::page_size_bytes);
    const auto payload_size_bytes = get_arg(args::payload_size_bytes);
    const auto max_pages_per_packet = get_arg(args::max_pages_per_packet);
    const auto page_segments = get_arg(args::page_segments);
    const uint32_t receive_semaphore_addr = GlobalSemaphore(global_sem::receive_semaphore).address();
    const bool dst_is_forward = get_arg(args::dst_is_forward);

    const uint32_t aligned_page_size_bytes = round_up(page_size_bytes, alignment);

    Noc noc;
    DataflowBuffer sender_dfb(dfb::sender);
    DataflowBuffer packet_header_dfb(dfb::packet_header);
    DataflowBuffer packet_dfb(dfb::packet);

    // The connection to the fabric router on the side toward the receiver: forward or backward, whichever this
    // device's program binds.
    auto fabric_connection = FabricConnectionManager::build_from_optional_bindings<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(
        fabric::get_token_if_present<"forward">(), fabric::get_token_if_present<"backward">());

    // set up packet header buffer
    packet_header_dfb.reserve_back(1);
    uint32_t packet_header_addr = packet_header_dfb.get_write_ptr();
    packet_header_dfb.push_back(1);

    auto* packet_header_ptr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(packet_header_addr);
    fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)packet_header_ptr, dst_num_hops);

    // Each page of the intermediate buffer is one packet.
    const auto dst_buffer = TensorAccessor(tensor::intermediate);

    // working memory to hold coalesced packet
    packet_dfb.reserve_back(1);
    const uint32_t packet_base_addr = packet_dfb.get_write_ptr();
    packet_dfb.push_back(1);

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
        sender_dfb.wait_front(1);
        const uint32_t src_page_base_addr = sender_dfb.get_read_ptr();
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
                // reuses the single-slot packet_dfb (the default overload leaves the source read in flight).
                perform_payload_send<true, true>(
                    connection_direction, packet_base_addr, payload_size_bytes, packet_header_ptr);

                // reset counters
                packet_page_idx = 0;
                curr_pages_per_packet = std::min(max_pages_per_packet, page_idx_end - page_idx - 1);

                ++packet_idx;
            }
        }
        sender_dfb.pop_front(1);
    }

    packet_header_dfb.reserve_back(1);
    const uint32_t sem_header_addr = packet_header_dfb.get_write_ptr();
    packet_header_dfb.push_back(1);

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
