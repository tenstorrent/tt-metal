// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ccl gather, a link's hub core, both data movement RISCs: NCRISC reads the device's own tiles of the link; each
// sends them to the landing cores of the peers on its side, one packet per group. Compile-time args: TensorAccessorArgs
// hidden. Runtime args: 0 rank, 1 link, 2 hidden, 3 landing addresses, 4-6 the counters, 7-14 the link's landing cores'
// NoC
//   (x, y), then the fabric connection.
#include "lane_ccl.h"

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1) * link_tiles;
    Counters counters;
    counters.load(4);
    const uint32_t call = counters.call();
    const uint32_t stage = get_write_ptr(cb_stage);
    Semaphore<> ready(sem_ready), done(sem_done);
#if defined(COMPILE_FOR_NCRISC)
    constexpr auto hidden_args = TensorAccessorArgs<0>();
    const auto hidden = TensorAccessor(hidden_args, get_arg_val<uint32_t>(2));
    for (uint32_t t = 0; t < link_tiles; ++t) {
        noc_async_read(hidden.get_noc_addr(first + t), stage + t * half_bytes, half_bytes);
    }
#endif
    size_t connection_arg = 15;
    LineSender line;
    line.open<devices>(rank, connection_arg);
#if defined(COMPILE_FOR_NCRISC)
    noc_async_read_barrier();
    ready.set(1);
#else
    ready.wait(1);
#endif
    const uint32_t slot = landing_slot(get_arg_val<uint32_t>(3), call, rank);
    for (uint32_t p = 0; line.has_peers && p < link_groups; ++p) {
        const uint32_t x = get_arg_val<uint32_t>(7 + 2 * p), y = get_arg_val<uint32_t>(8 + 2 * p);
        noc_async_writes_flushed();
        fabric_multicast_noc_fused_unicast_with_atomic_inc(
            &line.connection,
            line.header,
            stage + packet_first(p) * half_bytes,
            group_size(p) * half_bytes,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(x, y, slot, 0), safe_get_noc_addr(x, y, counters.arrivals[call & 1], 0), 1, true},
            1,
            static_cast<uint8_t>(line.range));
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
