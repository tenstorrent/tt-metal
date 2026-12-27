// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A2A multicast write sender. Calls fabric_multicast_noc_unicast_write or
// fabric_multicast_noc_scatter_write with a list of destination device IDs.
// noc_packet_type: 0=NOC_UNICAST_WRITE, 4=NOC_UNICAST_SCATTER_WRITE.

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/a2a/api.h"

static constexpr uint32_t HORIZON_NOC_UNICAST_SCATTER_WRITE = 4u;

void kernel_main() {
    const uint32_t src_l1_addr = get_arg(args::src_l1_addr);
    const uint32_t dst_noc_x = get_arg(args::dst_noc_x);
    const uint32_t dst_noc_y = get_arg(args::dst_noc_y);
    const uint32_t dst_dev_id_0 = get_arg(args::dst_dev_id_0);
    const uint32_t dst_l1_addr_a = get_arg(args::dst_l1_addr_a);
    const uint32_t dst_l1_addr_b = get_arg(args::dst_l1_addr_b);
    const uint32_t chunk_size_a = get_arg(args::chunk_size_a);
    const uint32_t total_size = get_arg(args::total_size);
    const uint32_t noc_pkt_type = get_arg(args::noc_packet_type);

    const uint64_t noc_addr_a =
        get_noc_addr(static_cast<uint8_t>(dst_noc_x), static_cast<uint8_t>(dst_noc_y), dst_l1_addr_a);
    const uint64_t noc_addr_b =
        get_noc_addr(static_cast<uint8_t>(dst_noc_x), static_cast<uint8_t>(dst_noc_y), dst_l1_addr_b);

    using namespace tt::tt_fabric::a2a::experimental;

    uint8_t dst_dev_ids[1] = {static_cast<uint8_t>(dst_dev_id_0)};

    if (noc_pkt_type == HORIZON_NOC_UNICAST_SCATTER_WRITE) {
        tt::tt_fabric::NocUnicastScatterCommandHeader scatter_hdr(
            {noc_addr_a, noc_addr_b}, {static_cast<uint16_t>(chunk_size_a)});
        fabric_multicast_noc_scatter_write(dst_dev_ids, 1, 0u, src_l1_addr, total_size, scatter_hdr);
    } else {
        fabric_multicast_noc_unicast_write(
            dst_dev_ids, 1, 0u, src_l1_addr, total_size, tt::tt_fabric::NocUnicastCommandHeader{noc_addr_a});
    }

    noc_async_write_barrier();
}
