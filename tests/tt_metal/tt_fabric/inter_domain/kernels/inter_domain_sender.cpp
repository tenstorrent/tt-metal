// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

// Every data packet a malformed one the peer's inter-domain router drops: 1, a send type past every defined one; 2, a
// scatter write whose first chunk is longer than its payload. 0: well formed.
#ifndef MALFORMED
#define MALFORMED 0
#endif

// The exit toward `domain` in this core's exit table, looked up once per request: the entry's exit word, counted as
// accepted, or 0 when no entry holds an open exit for that domain, counted as rejected. The cache is invalidated
// first, so an entry the host changed is seen. The host stores an entry's domain before a nonzero exit, in one
// 16-byte line, so a nonzero exit read here belongs to the domain read after it.
uint32_t request_exit(volatile tt_l1_ptr tt::tt_fabric::InterDomainExitTable* table, uint32_t domain) {
    invalidate_l1_cache();
    for (uint32_t e = 0; e < tt::tt_fabric::INTER_DOMAIN_EXIT_ENTRIES; e++) {
        const uint32_t exit = table->entries[e].exit;
        if (tt::tt_fabric::inter_domain_exit_open(exit) && table->entries[e].domain_id == domain) {
            table->accepted = table->accepted + 1;
            return exit;
        }
    }
    table->rejected = table->rejected + 1;
    return 0;
}

// Hold number `n` (from 1), where `hold` is not null: `n` stored in hold[0], then a wait until the host stores `n` or
// more in hold[1].
void wait_for_release(volatile tt_l1_ptr uint32_t* hold, uint32_t n) {
    if (hold == nullptr) {
        return;
    }
    hold[0] = n;
    do {
        invalidate_l1_cache();
    } while (hold[1] < n);
}

// To each destination in turn over one connection, its own data, by the route to the exit its exit table holds for
// `dst_domain`, or in mode 3 to the destination itself; at the first destination the table rejects, it sends nothing
// more. The route by mode:
//   0: the cable's own connection, on the exit chip; the table decides only whether a request is sent
//   1: a router's on the exit chip's mesh, to the exit chip and out the cable (the exit's action)
//   2: a router's toward the exit chip's mesh, which routes the rest by the packet's domain exit
//   3: a unicast inside one domain, with the final destination as the target and no cable override; no exit table
//      lookup
// Then, where the marker group's count address is nonzero, one drain marker (get_inter_domain_drain_marker) on the
// same connection: 16 bytes into the inter-domain router's marker payload and +1 on its marker count, delivered on
// the marker's chip. Not in mode 0: there the connection is the cable's own and the marker would leave by it.
// Test hooks, each off at address 0: after each data packet it publishes, the run's count of them into `progress`;
// a hold (wait_for_release) before each request but the first and before the close.
void kernel_main() {
    size_t i = 0;
    const uint32_t src_addr = get_arg_val<uint32_t>(i++);
    const uint32_t header_addr = get_arg_val<uint32_t>(i++);
    const uint32_t num_packets = get_arg_val<uint32_t>(i++);
    const uint32_t packet_size = get_arg_val<uint32_t>(i++);
    const uint32_t route = get_arg_val<uint32_t>(i++);
    auto* table = reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::InterDomainExitTable*>(get_arg_val<uint32_t>(i++));
    const uint32_t dst_domain = get_arg_val<uint32_t>(i++);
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
    const uint32_t num_dsts = get_arg_val<uint32_t>(i++);
    const size_t dsts = i;
    i += num_dsts * 5;
    auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(i);

    sender.open();
    uint32_t holds = 0;
    uint32_t published = 0;
    for (uint32_t d = 0; d < num_dsts; d++) {
        if (d != 0) {
            wait_for_release(hold, ++holds);
        }
        const size_t a = dsts + d * 5;
        if (route == 3) {
            fabric_set_unicast_route(header, get_arg_val<uint32_t>(a + 4), get_arg_val<uint32_t>(a + 3));
        } else {
            const uint32_t exit = request_exit(table, dst_domain);
            if (exit == 0) {
                break;
            }
            const uint32_t exit_mesh = exit & 0xFFFF;
            const uint32_t exit_chip = (exit >> 16) & 0xFF;
            const uint32_t out_cable = exit >> 24;  // the cable's direction bit on the exit chip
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
                header->routing_fields.value = exit;
            }
        }
        const uint32_t dst_x = get_arg_val<uint32_t>(a);
        const uint32_t dst_y = get_arg_val<uint32_t>(a + 1);
        const uint32_t dst_addr = get_arg_val<uint32_t>(a + 2);
        header->dst_start_mesh_id = get_arg_val<uint32_t>(a + 3);
        header->dst_start_chip_id = get_arg_val<uint32_t>(a + 4);
        const uint32_t src = src_addr + d * num_packets * packet_size;
        for (uint32_t p = 0; p < num_packets; p++) {
            const uint32_t offset = p * packet_size;
            const uint64_t to = get_noc_addr(dst_x, dst_y, dst_addr + offset);
            header->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{to}, packet_size);
            if constexpr (MALFORMED == 1) {
                header->noc_send_type = static_cast<tt::tt_fabric::NocSendType>(tt::tt_fabric::NOC_SEND_TYPE_LAST + 1);
            } else if constexpr (MALFORMED == 2) {
                header->to_noc_unicast_scatter_write(
                    tt::tt_fabric::NocUnicastScatterCommandHeader(
                        {to, to + packet_size / 2}, {static_cast<uint16_t>(packet_size / 2)}),
                    packet_size);
                header->command_fields.unicast_scatter_write.chunk_size[0] = packet_size + 16;
            }
            sender.wait_for_empty_write_slot();
            sender.send_payload_without_header_non_blocking_from_address(src + offset, packet_size);
            sender.send_payload_flush_blocking_from_address(header_addr, sizeof(PACKET_HEADER_TYPE));
            if (progress != nullptr) {
                *progress = ++published;
            }
        }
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
        sender.wait_for_empty_write_slot();
        sender.send_payload_without_header_non_blocking_from_address(src_addr, kMarkerBytes);
        sender.send_payload_flush_blocking_from_address(header_addr, sizeof(PACKET_HEADER_TYPE));
    }
    wait_for_release(hold, ++holds);
    sender.close();
}
