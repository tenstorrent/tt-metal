// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// OrderingStress sender: multicasts num_writes sequence-numbered writes of varying size to every peer in peer_mask
// (layout in yukon_test_stress_common.hpp), with an atomic inc after every atomic_every writes, all published without
// waiting for completions. Then drains its credits and reports done to the coordinator. The coordinator (one sender)
// raises teardown on every pretend DE once every sender and receiver has reported.
//
// Runtime args: peer_mask, self_node, src, dst_noc_x, dst_noc_y, buf_base, sem_base, coord_noc_x, coord_noc_y,
// done_l1, is_coordinator, total_done, teardown_addr, num_des, (x, y) per DE.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/fabric_dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/fabric_pull.hpp"
#include "yukon_test_stress_common.hpp"

constexpr uint32_t num_writes = get_arg(args::num_writes);
constexpr uint32_t atomic_every = get_arg(args::atomic_every);
constexpr auto kTopology = tt::tt_fabric::Topology::AllToAll;
static_assert(num_writes <= yukon_stress::kMaxWrites && atomic_every > 0);

void kernel_main() {
    uint32_t i = 0;
    const uint32_t peer_mask = get_arg_val<uint32_t>(i++);
    const uint32_t self_node = get_arg_val<uint32_t>(i++);
    const uint32_t src = get_arg_val<uint32_t>(i++);
    const uint32_t dst_x = get_arg_val<uint32_t>(i++);
    const uint32_t dst_y = get_arg_val<uint32_t>(i++);
    const uint32_t buf_base = get_arg_val<uint32_t>(i++);
    const uint32_t sem_base = get_arg_val<uint32_t>(i++);
    const uint32_t coord_x = get_arg_val<uint32_t>(i++);
    const uint32_t coord_y = get_arg_val<uint32_t>(i++);
    const uint32_t done_l1 = get_arg_val<uint32_t>(i++);
    const uint32_t is_coordinator = get_arg_val<uint32_t>(i++);
    const uint32_t total_done = get_arg_val<uint32_t>(i++);
    const uint32_t teardown_addr = get_arg_val<uint32_t>(i++);
    const uint32_t num_des = get_arg_val<uint32_t>(i++);

    using RequestSet =
        tt::tt_fabric::FabricPullRequestSet<FabricPacketHeader<kTopology>, tt::tt_fabric::fabric_max_routes<kTopology>>;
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
        const uint64_t sem = get_noc_addr(dst_x, dst_y, sem_base + src * yukon_stress::kSemStride);
        for (uint32_t s = 0; s < num_writes; s++) {
            const uint32_t slot = buf_base + (src * num_writes + s) * yukon_stress::kStressSlotBytes;
            fabric.set_async_write_multicast_state<kTopology>(request, route);
            fabric.async_write_multicast_with_state(
                request, payload, get_noc_addr(dst_x, dst_y, slot), yukon_stress::stress_size(s));
            if ((s + 1) % atomic_every == 0) {
                fabric.set_atomic_inc_multicast_state<kTopology>(request, route);
                fabric.atomic_inc_multicast_with_state(request, sem, 1, /*flush=*/true);
            }
        }
        payload.finish();
    }

    // Every publish has reached the router before this sender reports done (and so before any teardown).
    noc_async_atomic_barrier();
    noc_semaphore_inc(get_noc_addr(coord_x, coord_y, done_l1), 1);
    noc_async_atomic_barrier();
    if (is_coordinator == 0) {
        return;
    }
    volatile uint32_t* done =
        reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(done_l1) + MEM_L1_UNCACHED_BASE);
    while (*done < total_done) {
    }
    for (uint32_t d = 0; d < num_des; d++) {
        const uint32_t x = get_arg_val<uint32_t>(i++);
        const uint32_t y = get_arg_val<uint32_t>(i++);
        noc_semaphore_inc(get_noc_addr(x, y, teardown_addr), 1);
    }
    noc_async_atomic_barrier();
}
