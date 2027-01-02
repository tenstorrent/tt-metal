// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A sender the host never stops: it floods one fabric destination with unicast writes until the test's
// close tears the fabric down under it (S1, S2), exits without closing its connection (S4a), or watches
// the router's status word and closes only after the router terminated (S4b).
//
// Compile-time args: 0 source_buffer_address, 1 payload_bytes, 2 stop_flag_address (the test never sets it),
// 3 counter_address (packets sent, read by the host), 4 target_noc_x, 5 target_noc_y, 6 remote_buffer_addr,
// 7 mode (0 flood, 1 connect_no_close, 2 close_after_term), 8 router_status_address, 9 terminated_word,
// 10 packets_before_exit (mode 1), 11 scratch_address (mode 2's status read).
// Runtime args: 0 dst_dev_id, 1 dst_mesh_id, then the fabric connection args.

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"

// Stage markers in the counter word before the first packet: the host tells a sender that never opened from one
// that opened and never sent.
constexpr uint32_t STAGE_STARTED = 0xC0000001;
constexpr uint32_t STAGE_BUILT = 0xC0000002;
constexpr uint32_t STAGE_OPEN = 0xC0000003;

void kernel_main() {
    constexpr uint32_t payload_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t stop_flag_address = get_compile_time_arg_val(2);
    constexpr uint32_t counter_address = get_compile_time_arg_val(3);
    constexpr uint32_t target_noc_x = get_compile_time_arg_val(4);
    constexpr uint32_t target_noc_y = get_compile_time_arg_val(5);
    constexpr uint32_t remote_buffer_addr = get_compile_time_arg_val(6);
    constexpr uint32_t mode = get_compile_time_arg_val(7);
    constexpr uint32_t router_status_address = get_compile_time_arg_val(8);
    constexpr uint32_t terminated_word = get_compile_time_arg_val(9);
    constexpr uint32_t packets_before_exit = get_compile_time_arg_val(10);
    constexpr uint32_t scratch_address = get_compile_time_arg_val(11);

    size_t arg_idx = 0;
    const uint32_t dst_dev_id = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_mesh_id = get_arg_val<uint32_t>(arg_idx++);
    volatile tt_l1_ptr uint32_t* stop = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stop_flag_address);
    volatile tt_l1_ptr uint32_t* counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counter_address);
    volatile tt_l1_ptr uint32_t* scratch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_address);
    *stop = 0;
    *counter = STAGE_STARTED;  // the host reads the stage until packets flow, then the packet count
    auto connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    *counter = STAGE_BUILT;
    connection.open();
    *counter = STAGE_OPEN;

    auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(PacketHeaderPool::allocate_header());
    const uint64_t target = get_noc_addr(target_noc_x, target_noc_y, remote_buffer_addr);
    const uint64_t router_status = get_noc_addr(connection.edm_noc_x, connection.edm_noc_y, router_status_address);

    uint32_t sent = 0;
    while (*stop == 0) {
        fabric_set_unicast_route(header, static_cast<uint16_t>(dst_dev_id), static_cast<uint16_t>(dst_mesh_id));
        header->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{target}, payload_bytes);
        connection.wait_for_empty_write_slot();
        connection.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(header), payload_bytes);
        *counter = ++sent;  // packets sent so far (below 0xC0000000)
        if constexpr (mode == 1) {
            if (sent >= packets_before_exit) {
                return;  // the connection stays open: S4a
            }
        }
        if constexpr (mode == 2) {
            if ((sent & 0xff) == 0) {
                noc_async_read(router_status, scratch_address, sizeof(uint32_t));
                noc_async_read_barrier();
                if (*scratch == terminated_word) {
                    break;  // the router is gone: close against a terminated router, S4b
                }
            }
        }
    }
    connection.close();
}
