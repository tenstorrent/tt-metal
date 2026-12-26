// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ccl reduce-scatter, a link's hub core, both data movement RISCs: the link's tiles of each peer's slice of the
// partial go straight to that peer's summing cores, one packet per group. On the line BRISC serves the ranks above,
// NCRISC those below; on the ring (QWEN38_RING_ROUTE) link 0 reaches the opposite device forward, link 1 backward.
// Compile-time args: TensorAccessorArgs partial.
// Runtime args: 0 rank, 1 link, 2 partial, 3 landing addresses, 4-6 the counters, 7-14 the link's summing cores' NoC
//   (x, y), then the fabric connection.
#include "lane_ccl.h"

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), link = get_arg_val<uint32_t>(1);
    constexpr auto partial_args = TensorAccessorArgs<0>();
    const auto partial = TensorAccessor(partial_args, get_arg_val<uint32_t>(2));
    Counters counters;
    counters.load(4);
    const uint32_t call = counters.call();
    const uint32_t slot = landing_slot(get_arg_val<uint32_t>(3), call, rank);
    Semaphore<> done(sem_done);
#if defined(QWEN38_RING_ROUTE)
    const uint32_t forward = link == 0 ? 2 : 1;
#else
    const uint32_t forward = devices - 1 - rank;
#endif
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t step = 1;
    const uint32_t hops = forward;
    const uint32_t stage = get_write_ptr(cb_stage);
#else
    constexpr uint32_t step = devices - 1;
    const uint32_t hops = devices - 1 - forward;
    const uint32_t stage = get_write_ptr(cb_stage) + forward * link_tiles * half_bytes;
#endif
    for (uint32_t h = 1; h <= hops; ++h) {
        const uint32_t peer = (rank + h * step) % devices;
        for (uint32_t t = 0; t < link_tiles; ++t) {
            noc_async_read(
                partial.get_noc_addr(peer * slice_tiles + link * link_tiles + t),
                stage + ((h - 1) * link_tiles + t) * half_bytes,
                half_bytes);
        }
    }
    size_t connection_arg = 15;
    LineSender line;
    line.open<devices>(rank, connection_arg);
    noc_async_read_barrier();
    for (uint32_t h = hops; h > 0; --h) {
        for (uint32_t p = 0; p < link_groups; ++p) {
            const uint32_t x = get_arg_val<uint32_t>(7 + 2 * p), y = get_arg_val<uint32_t>(8 + 2 * p);
            noc_async_writes_flushed();
            fabric_unicast_noc_fused_unicast_with_atomic_inc(
                &line.connection,
                line.header,
                stage + ((h - 1) * link_tiles + packet_first(p)) * half_bytes,
                group_size(p) * half_bytes,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    safe_get_noc_addr(x, y, slot, 0), safe_get_noc_addr(x, y, counters.arrivals[call & 1], 0), 1, true},
                static_cast<uint8_t>(h));
        }
    }
    line.close();
#if defined(COMPILE_FOR_BRISC)
    done.wait(1);  // NCRISC has read the call count
    counters.step(call);
#else
    done.set(1);
#endif
    noc_async_full_barrier();
}
