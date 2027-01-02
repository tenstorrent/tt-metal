// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc_semaphore.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "ring_indexer_gather.hpp"

void kernel_main() {
    using namespace indexer_gather;
    using namespace tt::tt_fabric;
    Port port;
    const auto scratch = TensorAccessor(scratch_args, get_common_arg_val<uint32_t>(rt::Scratch), page_bytes);
    const auto started = get_common_arg_val<uint32_t>(rt::Started);
    size_t arg = 1 + hops;
    const auto start_x = get_arg_val<uint32_t>(arg++);
    const auto start_y = get_arg_val<uint32_t>(arg++);
    const auto peer_x = get_arg_val<uint32_t>(arg++);
    const auto peer_y = get_arg_val<uint32_t>(arg++);
    const ccl_routing_utils::line_unicast_route_info_t route{
        .dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(arg++)),
        .dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(arg++))};
    auto connection = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    // Each batch flushes before reusing its headers or payload.
    volatile tt_l1_ptr PACKET_HEADER_TYPE* headers[batch];
    for (auto& header : headers) {
        header = PacketHeaderPool::allocate_header();
        ccl_routing_utils::fabric_set_line_unicast_route(header, route);
    }
    connection.open();
    const auto signal_peer = [&](uint64_t addr) {
        headers[0]->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{addr, 1, true});
        connection.wait_for_empty_write_slot();
        connection.send_payload_flush_blocking_from_address(
            reinterpret_cast<uint32_t>(headers[0]), sizeof(PACKET_HEADER_TYPE));
    };
    const auto consume = [&](uint32_t addr, uint32_t count) {
        noc_semaphore_inc(get_noc_addr(addr), 0u - count);
        port.noc.async_atomic_barrier();
    };

    // Fence reuse of scratch. Our downstream peer sends the matching signal in the reverse direction.
    signal_peer(get_noc_addr(start_x, start_y, started));
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(started), 1);
    consume(started, 1);

    // Every link signals the K multicast sources independently. Only the opposite shard
    // needs both directions to finish before scoring.
    const auto publish = [&](uint32_t hop) {
        port.wait_for(hop);
        Semaphore<> ready(get_named_compile_time_arg_val("first_semaphore") + port.id);
        for (uint32_t i = 0; i < get_named_compile_time_arg_val("receivers"); ++i) {
            ready.up(
                port.noc,
                get_common_arg_val<uint32_t>(rt::Receivers + 2 * i),
                get_common_arg_val<uint32_t>(rt::Receivers + 2 * i + 1),
                1);
        }
    };
    const auto downstream = get_noc_addr(peer_x, peer_y, port.arrived);
    for (uint32_t hop = 0; hop < hops; ++hop) {
        if (hop > 0) {
            publish(hop);
        }
        const auto base = port.scratch_base(hop);
        const bool sent =
            port.transfer<false>(hop, [&](uint32_t src, uint32_t page, uint32_t pages, uint32_t slot, bool last) {
                // Resolve the destination bank on the fabric router's NoC.
                const auto dst = linear::addrgen_detail::get_noc_address(scratch, base + page);
                auto* header = headers[slot];
                const auto bytes = pages * page_bytes;
                if (last) {
                    header->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{dst, downstream, 1, true}, bytes);
                } else {
                    header->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                }
                connection.wait_for_empty_write_slot();
                connection.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(header));
            });
        if (!sent) {
            signal_peer(downstream);
        }
    }
    connection.close();
    publish(hops);
    consume(port.arrived, hops);
}
