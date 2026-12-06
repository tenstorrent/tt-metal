// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sends one DFB entry to a peer node through the real pull-fabric worker API (Fabric::async_write_multicast_with_state
// over the Yukon dedicated-queue sender), waits for the router's credits (FabricDataflowBuffer::finish), then raises
// teardown on every pretend DE with a NoC atomic.
//
// Runtime args: peer_mask, self_node, dst_noc_x, dst_noc_y, dst_l1, teardown_addr, num_des, then (x, y) per DE.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/fabric_dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/fabric_pull.hpp"

constexpr uint32_t num_bytes = get_arg(args::num_bytes);
constexpr uint32_t num_writes = get_arg(args::num_writes);
constexpr auto kTopology = tt::tt_fabric::Topology::AllToAll;

void kernel_main() {
    uint32_t i = 0;
    const uint32_t peer_mask = get_arg_val<uint32_t>(i++);
    const uint32_t self_node = get_arg_val<uint32_t>(i++);
    const uint32_t dst_x = get_arg_val<uint32_t>(i++);
    const uint32_t dst_y = get_arg_val<uint32_t>(i++);
    const uint32_t dst_l1 = get_arg_val<uint32_t>(i++);
    const uint32_t teardown_addr = get_arg_val<uint32_t>(i++);
    const uint32_t num_des = get_arg_val<uint32_t>(i++);

    using RequestSet = tt::tt_fabric::
        FabricPullRequestSet<FabricPacketHeader<kTopology>, tt::tt_fabric::fabric_max_routes<kTopology>>;
    Scratchpad<volatile RequestSet> requests(scratch::fabric_requests);
    auto* request = requests.local_mem().get_unsafe_ptr();

    FabricMcastRouteArgs<kTopology> route{};
    route.routes[0].peer_mask = peer_mask;
    route.routes[0].self_node = static_cast<uint8_t>(self_node);
    route.num_routes = 1;
    route.include_self = false;

    {
        FabricDataflowBuffer payload(dfb::payload);
        Fabric fabric;
        fabric.set_async_write_multicast_state<kTopology>(request, route);
        // One write per DFB entry; each takes the next transaction id, so ids 0..num_writes-1 all get credited.
        for (uint32_t e = 0; e < num_writes; e++) {
            fabric.async_write_multicast_with_state(
                request, payload, get_noc_addr(dst_x, dst_y, dst_l1 + e * num_bytes), num_bytes);
        }
        payload.finish();  // returns once the router has credited every peer's source read
    }

    for (uint32_t d = 0; d < num_des; d++) {
        const uint32_t x = get_arg_val<uint32_t>(i++);
        const uint32_t y = get_arg_val<uint32_t>(i++);
        noc_semaphore_inc(get_noc_addr(x, y, teardown_addr), 1);
    }
    noc_async_atomic_barrier();
}
