// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"

// Every data packet a malformed one the peer's inter-domain router drops: 1, a read unsupported by VC2; 2, a
// scatter write whose first chunk is longer than its payload. 0: well formed.
#ifndef MALFORMED
#define MALFORMED 0
#endif
// How often the whole list of destinations is sent.
#ifndef REPEATS
#define REPEATS 1
#endif

// To each destination in turn over one connection, its own data, by the route to the target chip:
//   0: the cable's own connection, on the exit chip
//   1: a router's on the exit chip's mesh, to the exit chip and out the cable (its direction bit)
//   2: a router's toward the exit chip's mesh, which routes the rest by the packet's domain exit
//   3: a unicast inside one domain, with the final destination as the target and no cable override
// HALVE_SECOND_REQUEST_PACKETS keeps the second request's byte count and halves its packet size.
// Fused: each packet's write with an increment of the destination's semaphore.
// Then, where the marker group's count address is nonzero, one drain marker (get_inter_domain_drain_marker) on the
// same connection: 16 bytes into the inter-domain router's marker payload and +1 on its marker count, delivered on
// the marker's chip. Not in mode 0: there the connection is the cable's own and the marker would leave by it.
// Test hooks, each off at address 0: after each data packet it publishes, the run's count of them into `progress`;
// a hold before each request but the first and before the marker or close. With both hooks, progress[1] is the
// channel capacity, progress[2] the free slots after publication, and each hold requires all data credits back.
void kernel_main() {
    size_t i = 0;
    const uint32_t src_addr = get_arg_val<uint32_t>(i++);
    const uint32_t header_addr = get_arg_val<uint32_t>(i++);
    const uint32_t request_packets = get_arg_val<uint32_t>(i++);
    const uint32_t request_packet_size = get_arg_val<uint32_t>(i++);
    const bool fused = get_arg_val<uint32_t>(i++) != 0;
    const uint32_t route = get_arg_val<uint32_t>(i++);
    const uint32_t exit_chip = get_arg_val<uint32_t>(i++);
    const uint32_t exit_mesh = get_arg_val<uint32_t>(i++);
    const uint32_t out_cable = get_arg_val<uint32_t>(i++);  // the cable's direction bit on the exit chip
    const uint32_t marker_chip = get_arg_val<uint32_t>(i++);
    const uint32_t marker_mesh = get_arg_val<uint32_t>(i++);
    const uint32_t marker_x = get_arg_val<uint32_t>(i++);
    const uint32_t marker_y = get_arg_val<uint32_t>(i++);
    const uint32_t marker_payload_addr = get_arg_val<uint32_t>(i++);
    const uint32_t marker_count_addr = get_arg_val<uint32_t>(i++);
    auto* progress = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(i++));
    auto* hold = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(i++));
    auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(header_addr);
    for (uint32_t w = 0; w < sizeof(PACKET_HEADER_TYPE) / sizeof(uint32_t); w++) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(header_addr)[w] = 0;
    }
    if (route != 0) {
        fabric_set_unicast_route(header, exit_chip, exit_mesh);
    }
    if (route == 1) {
        for (uint32_t b = 0; b < sizeof(header->route_buffer); b++) {
            if (header->route_buffer[b] & Routing2DCodec::ACTION_LOCAL_DELIVER) {
                header->route_buffer[b] = out_cable;
            }
        }
    } else if (route == 2) {
        header->routing_fields.value = exit_mesh | (exit_chip << 16) | (out_cable << 24);
    }
    const uint32_t num_dsts = get_arg_val<uint32_t>(i++);
    const size_t dsts = i;
    constexpr size_t dst_args = 6;
    i += num_dsts * dst_args;
    auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(i);

    sender.open();
    if (progress != nullptr && hold != nullptr) {
        progress[1] = sender.num_buffers_per_channel;
    }
    uint32_t holds = 0;
    uint32_t published = 0;
    for (uint32_t n = 0; n < REPEATS * num_dsts; n++) {
        const uint32_t d = n % num_dsts;
        if (n != 0 && hold != nullptr) {
            hold[0] = ++holds;
            noc_semaphore_wait_min(&hold[1], holds);
        }
#if defined(HALVE_SECOND_REQUEST_PACKETS) && HALVE_SECOND_REQUEST_PACKETS
        const bool halve = d == 1;
#else
        constexpr bool halve = false;
#endif
        const uint32_t packet_size = halve ? request_packet_size / 2 : request_packet_size;
        const uint32_t num_packets = halve ? request_packets * 2 : request_packets;
        const size_t a = dsts + d * dst_args;
        const uint32_t dst_x = get_arg_val<uint32_t>(a);
        const uint32_t dst_y = get_arg_val<uint32_t>(a + 1);
        const uint32_t dst_addr = get_arg_val<uint32_t>(a + 2);
        header->dst_start_mesh_id = get_arg_val<uint32_t>(a + 3);
        header->dst_start_chip_id = get_arg_val<uint32_t>(a + 4);
        const uint32_t sem_addr = get_arg_val<uint32_t>(a + 5);
        const uint32_t src = src_addr + d * num_packets * packet_size;
        for (uint32_t p = 0; p < num_packets; p++) {
            const uint32_t offset = p * packet_size;
            const uint64_t dst = get_noc_addr(dst_x, dst_y, dst_addr + offset);
            if (fused) {
                header->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        dst, get_noc_addr(dst_x, dst_y, sem_addr), 1, true},
                    packet_size);
            } else {
                header->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst}, packet_size);
            }
            if constexpr (MALFORMED == 1) {
                header->noc_send_type = tt::tt_fabric::NocSendType::NOC_UNICAST_READ;
            } else if constexpr (MALFORMED == 2) {
                header->to_noc_unicast_scatter_write(
                    tt::tt_fabric::NocUnicastScatterCommandHeader(
                        {dst, dst + packet_size / 2}, {static_cast<uint16_t>(packet_size / 2)}),
                    packet_size);
                header->command_fields.unicast_scatter_write.chunk_size[0] = packet_size + 16;
            }
            sender.wait_for_empty_write_slot();
            sender.send_payload_without_header_non_blocking_from_address(src + offset, packet_size);
            sender.send_payload_flush_blocking_from_address(header_addr, sizeof(PACKET_HEADER_TYPE));
            if (progress != nullptr) {
                if (hold != nullptr) {
                    progress[2] = sender.get_num_free_write_slots();
                }
                *progress = ++published;
            }
        }
        if (progress != nullptr && hold != nullptr) {
            while (sender.get_num_free_write_slots() != sender.num_buffers_per_channel) {
            }
        }
    }
    if (hold != nullptr) {
        hold[0] = ++holds;
        noc_semaphore_wait_min(&hold[1], holds);
    }
    if (marker_count_addr != 0) {
        ASSERT(route != 0);
        constexpr uint32_t kMarkerBytes = 16;
        fabric_set_unicast_route(header, marker_chip, marker_mesh);
        header->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                get_noc_addr(marker_x, marker_y, marker_payload_addr),
                get_noc_addr(marker_x, marker_y, marker_count_addr),
                1,
                /*flush=*/true},
            kMarkerBytes);
        tt::tt_fabric::fabric_async_write<0>(sender, header, src_addr, kMarkerBytes);
    }
    sender.close();
}
