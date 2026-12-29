// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

// Every data packet a malformed one the peer's inter-domain router drops: 1, a read unsupported by VC2; 2, a
// scatter write whose first chunk is longer than its payload; 3, a unicast write with no payload; 4, a fused write with
// no payload; 5, a 256-byte scatter write of two chunks whose first (even packets) or last (odd packets) is empty.
// 0: well formed. 6: well formed, the legal packets nearest those, in turn by packet: two 128-byte scatter writes and
// an increment of the word after them, an inline write of the packet's index, an atomic increment.
#ifndef MALFORMED
#define MALFORMED 0
#endif

// To each destination in turn over one connection, its own data, by the route to the target chip:
//   0: the cable's own connection, on the exit chip
//   1: a router's on the exit chip's mesh, to the exit chip and out the cable (its direction bit)
//   2: a router's toward the exit chip's mesh, which routes the rest by the packet's domain exit
//   3: a unicast inside one domain, with the final destination as the target and no cable override
// Fused: each packet's write with an increment of the destination's semaphore.
void kernel_main() {
    size_t i = 0;
    const uint32_t src_addr = get_arg_val<uint32_t>(i++);
    const uint32_t header_addr = get_arg_val<uint32_t>(i++);
    const uint32_t num_packets = get_arg_val<uint32_t>(i++);
    const uint32_t packet_size = get_arg_val<uint32_t>(i++);
    const bool fused = get_arg_val<uint32_t>(i++) != 0;
    const uint32_t route = get_arg_val<uint32_t>(i++);
    const uint32_t exit_chip = get_arg_val<uint32_t>(i++);
    const uint32_t exit_mesh = get_arg_val<uint32_t>(i++);
    const uint32_t out_cable = get_arg_val<uint32_t>(i++);  // the cable's direction bit on the exit chip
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
    for (uint32_t d = 0; d < num_dsts; d++) {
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
            } else if constexpr (MALFORMED == 3) {
                header->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst}, 0);
            } else if constexpr (MALFORMED == 4) {
                header->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        dst, get_noc_addr(dst_x, dst_y, sem_addr), 1, true},
                    0);
            } else if constexpr (MALFORMED == 5) {
                header->to_noc_unicast_scatter_write(
                    tt::tt_fabric::NocUnicastScatterCommandHeader({dst, dst + 128}, {128}), 256);
                header->command_fields.unicast_scatter_write.chunk_size[0] = p % 2 == 0 ? 0 : 256;
            } else if constexpr (MALFORMED == 6) {
                if (p % 3 == 0) {
                    header->to_noc_fused_unicast_scatter_write_atomic_inc(
                        tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader(
                            {dst, dst + 128}, dst + 256, {128}, 1),
                        256);
                } else if (p % 3 == 1) {
                    header->to_noc_unicast_inline_write(tt::tt_fabric::NocUnicastInlineWriteCommandHeader{dst, p});
                } else {
                    header->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{dst, 1});
                }
            }
            sender.wait_for_empty_write_slot();
            // Watcher's NoC sanitizer would stop this kernel on an empty write
            if (const uint32_t payload_size = header->payload_size_bytes; payload_size != 0) {
                sender.send_payload_without_header_non_blocking_from_address(src + offset, payload_size);
            }
            sender.send_payload_flush_blocking_from_address(header_addr, sizeof(PACKET_HEADER_TYPE));
        }
    }
    sender.close();
}
