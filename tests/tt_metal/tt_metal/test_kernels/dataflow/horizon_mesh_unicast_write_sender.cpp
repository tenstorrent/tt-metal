// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Unified Mesh-API unicast/scatter write sender.
// Dispatches at runtime on noc_packet_type (0=unicast, 4=scatter) and with_state (0/1).
// Multicast: if any of mcast_e/w/n/s is non-zero, dst_dev_id is treated as anchor_dev_id.

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "api/debug/dprint.h"

static constexpr uint32_t HORIZON_NOC_UNICAST_SCATTER_WRITE = 4u;

void kernel_main() {
    const uint32_t src_l1_addr = get_arg(args::src_l1_addr);
    const uint32_t dst_noc_x = get_arg(args::dst_noc_x);
    const uint32_t dst_noc_y = get_arg(args::dst_noc_y);
    const uint32_t dst_dev_id = get_arg(args::dst_dev_id);
    const uint32_t dst_l1_addr_a = get_arg(args::dst_l1_addr_a);
    const uint32_t dst_l1_addr_b = get_arg(args::dst_l1_addr_b);
    const uint32_t chunk_size_a = get_arg(args::chunk_size_a);
    const uint32_t total_size = get_arg(args::total_size);
    const uint32_t noc_pkt_type = get_arg(args::noc_packet_type);
    const uint32_t with_state = get_arg(args::with_state);
    const uint32_t mcast_e = get_arg(args::mcast_e);
    const uint32_t mcast_w = get_arg(args::mcast_w);
    const uint32_t mcast_n = get_arg(args::mcast_n);
    const uint32_t mcast_s = get_arg(args::mcast_s);

    const uint64_t noc_addr_a =
        get_noc_addr(static_cast<uint8_t>(dst_noc_x), static_cast<uint8_t>(dst_noc_y), dst_l1_addr_a);
    const uint64_t noc_addr_b =
        get_noc_addr(static_cast<uint8_t>(dst_noc_x), static_cast<uint8_t>(dst_noc_y), dst_l1_addr_b);

    using namespace tt::tt_fabric;
    using namespace tt::tt_fabric::mesh::experimental;

    volatile tt_l1_ptr PACKET_HEADER_TYPE* ph = PacketHeaderPool::allocate_header();

    if (mcast_e | mcast_w | mcast_n | mcast_s) {
        const MeshMcastRange mcast_range{
            static_cast<uint8_t>(mcast_e),
            static_cast<uint8_t>(mcast_w),
            static_cast<uint8_t>(mcast_n),
            static_cast<uint8_t>(mcast_s)};
        const uint8_t anchor = static_cast<uint8_t>(dst_dev_id);
        if (noc_pkt_type == HORIZON_NOC_UNICAST_SCATTER_WRITE) {
            NocUnicastScatterCommandHeader scatter_hdr({noc_addr_a, noc_addr_b}, {static_cast<uint16_t>(chunk_size_a)});
            if (with_state) {
                fabric_multicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::All>(
                    ph, anchor, 0u, mcast_range, scatter_hdr, static_cast<uint16_t>(total_size));
                fabric_multicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::None>(
                    (tt_l1_ptr WorkerToFabricEdmSender*)nullptr, ph, src_l1_addr, scatter_hdr, 0u);
            } else {
                fabric_multicast_noc_scatter_write<WorkerToFabricEdmSender>(
                    (tt_l1_ptr WorkerToFabricEdmSender*)nullptr,
                    (volatile PACKET_HEADER_TYPE*)nullptr,
                    anchor,
                    0u,
                    mcast_range,
                    src_l1_addr,
                    total_size,
                    scatter_hdr);
            }
        } else {
            if (with_state) {
                fabric_multicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    ph,
                    anchor,
                    0u,
                    mcast_range,
                    NocUnicastCommandHeader{noc_addr_a},
                    static_cast<uint16_t>(total_size));
                fabric_multicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::None>(
                    (tt_l1_ptr WorkerToFabricEdmSender*)nullptr, ph, src_l1_addr, NocUnicastCommandHeader{}, 0u);
            } else {
                fabric_multicast_noc_unicast_write<WorkerToFabricEdmSender, false>(
                    (tt_l1_ptr WorkerToFabricEdmSender*)nullptr,
                    (volatile PACKET_HEADER_TYPE*)nullptr,
                    anchor,
                    0u,
                    mcast_range,
                    src_l1_addr,
                    total_size,
                    NocUnicastCommandHeader{noc_addr_a});
            }
        }
    } else {
        if (noc_pkt_type == HORIZON_NOC_UNICAST_SCATTER_WRITE) {
            NocUnicastScatterCommandHeader scatter_hdr({noc_addr_a, noc_addr_b}, {static_cast<uint16_t>(chunk_size_a)});
            if (with_state) {
                fabric_unicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::All>(
                    ph, static_cast<uint8_t>(dst_dev_id), 0u, scatter_hdr, static_cast<uint16_t>(total_size));
                fabric_unicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::None>(
                    (tt_l1_ptr WorkerToFabricEdmSender*)nullptr, ph, src_l1_addr, scatter_hdr, 0u);
            } else {
                fabric_unicast_noc_scatter_write<WorkerToFabricEdmSender, false>(
                    (tt_l1_ptr WorkerToFabricEdmSender*)nullptr,
                    (volatile PACKET_HEADER_TYPE*)nullptr,
                    static_cast<uint8_t>(dst_dev_id),
                    0u,
                    src_l1_addr,
                    total_size,
                    scatter_hdr);
            }
        } else {
            if (with_state) {
                fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    ph,
                    static_cast<uint8_t>(dst_dev_id),
                    0u,
                    NocUnicastCommandHeader{noc_addr_a},
                    static_cast<uint16_t>(total_size));
                fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::None>(
                    (tt_l1_ptr WorkerToFabricEdmSender*)nullptr, ph, src_l1_addr, NocUnicastCommandHeader{}, 0u);
            } else {
                NocUnicastCommandHeader uhdr{noc_addr_a};
                fabric_unicast_noc_unicast_write<WorkerToFabricEdmSender, false>(
                    (tt_l1_ptr WorkerToFabricEdmSender*)nullptr,
                    (volatile PACKET_HEADER_TYPE*)nullptr,
                    static_cast<uint8_t>(dst_dev_id),
                    0u,
                    src_l1_addr,
                    total_size,
                    uhdr);
            }
        }
    }

    noc_async_write_barrier();
}
