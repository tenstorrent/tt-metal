// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// link_rate_knobs bare one-hop stream sender (BRISC, NoC1). Sends num_pkts packets of pkt_bytes from a fixed L1
// source to the neighbour (L1 landing ring of `group` slots, or DRAM pages round-robin over banks), with the
// op's sender loop: header ring of `group`, send_current_slot_non_blocking, flush per `group` packets. The last
// packet is a fused write + atomic increment of the receiver's arrival counter. No CB, no DRAM reads: the
// producer is infinite, so the time is the link + router + landing cost alone.
// Raw WorkerToFabricEdmSender: no kernel_lib helper covers fabric packets.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace tt::tt_fabric;

void kernel_main() {
    constexpr uint32_t pkt_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t group = get_compile_time_arg_val(1);
    constexpr uint32_t land_dram = get_compile_time_arg_val(2);
    constexpr uint32_t num_pages = get_compile_time_arg_val(3);  // DRAM landing pages
    constexpr auto land_args = TensorAccessorArgs<4>();

    size_t a = 0;
    const uint32_t src = get_read_ptr(0);  // CB 0: group x pkt_bytes source slots (contents irrelevant)
    const uint32_t num_pkts = get_arg_val<uint32_t>(a++);
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint32_t land_addr = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const auto land = TensorAccessor(land_args, land_addr, pkt_bytes);

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[group];
    for (uint32_t h = 0; h < group; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        (void)fabric_set_unicast_route(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    conn.open();
    const uint64_t arrival_noc = get_noc_addr(peer_x, peer_y, arrival_addr);
    uint32_t h = 0;
    for (uint32_t i = 0; i < num_pkts; ++i) {
        uint64_t dst;
        if constexpr (land_dram) {
            dst = land.get_noc_addr(i % num_pages, 0, 0);
        } else {
            dst = get_noc_addr(peer_x, peer_y, land_addr + h * pkt_bytes);
        }
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
        if (i + 1 == num_pkts) {
            hdr->to_noc_fused_unicast_write_atomic_inc(
                NocUnicastAtomicIncFusedCommandHeader{dst, arrival_noc, 1, true}, pkt_bytes);
        } else {
            hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, pkt_bytes);
        }
        conn.wait_for_empty_write_slot();
        conn.send_current_slot_non_blocking(src + h * pkt_bytes, pkt_bytes, reinterpret_cast<uint32_t>(hdr));
        if (++h == group) {
            h = 0;
            noc_async_writes_flushed();
        }
    }
    noc_async_writes_flushed();
    conn.close();
}
