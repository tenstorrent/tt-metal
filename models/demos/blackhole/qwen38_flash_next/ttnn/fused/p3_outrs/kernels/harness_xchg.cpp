// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Stand-alone harness of the out-projection + reduce-scatter P3 phases, the exchange core (P3's twin_xchg reduced to
// these phases): BRISC waits for every core's started raise (global count, fused/kernels/started.h), then per
// iteration i: release outproj (g = 2i + 1), wait its posts, round i (bytes per device), release sum (2i + 2), wait its
// posts; at the end release 2 x iterations + 1.  Round k uses slot (e0 + k) & 1 of the landing buffer (e0 = this RISC's
// instance word at land + 2 x slot bytes, +16 for NCRISC; BRISC advances its word before the final release, since the
// other cores read it at their start), device r's chunk at r x stride; the arrival counter is global
// (never reset): round k completes at (e0 + k + 1) x (devices - 1).  NCRISC sends the backward half of round k once
// BRISC raised `go` to k + 1.
// Compile-time args: 0 devices, 1 topology, 2 release sem, 3 ext sem, 4 go sem, 5 cores raising started, 6 iterations,
//   7 slot bytes, 8 stride, 9 posts outproj, 10 posts sum, 11 round bytes, 12 timeline cb (1 KB scratch), 13 gap ticks
//   (a wait before each outproj release, standing in for the phases P3 runs before it), 14.. accessor:
//   timeline (uint32 row: word 0 the start, then per iteration i four marks at 1 + 4 i: outproj released, its posts
//   complete, round complete, sum posts complete).
// Runtime args: 0 rank, 1 land, 2 arrival counter, 3 started addr, 4 calls addr, 5-9 grid rectangle, 10 timeline addr,
//   11.. route block + fabric connection.

#include "../../halfprog/kernels/halfprog.h"
#include "../../kernels/started.h"

using namespace halfprog;

constexpr uint32_t devices = get_compile_time_arg_val(0);
constexpr uint32_t topology = get_compile_time_arg_val(1);
constexpr uint32_t release_sem = get_compile_time_arg_val(2);
constexpr uint32_t ext_sem = get_compile_time_arg_val(3);
constexpr uint32_t go_sem = get_compile_time_arg_val(4);
constexpr uint32_t raisers = get_compile_time_arg_val(5);
constexpr uint32_t iterations = get_compile_time_arg_val(6);
constexpr uint32_t slot_bytes = get_compile_time_arg_val(7);
constexpr uint32_t stride = get_compile_time_arg_val(8);
constexpr uint32_t posts_out = get_compile_time_arg_val(9);
constexpr uint32_t posts_sum = get_compile_time_arg_val(10);
constexpr uint32_t bytes = get_compile_time_arg_val(11);
constexpr uint32_t timeline_cb = get_compile_time_arg_val(12);
constexpr auto timeline_args = TensorAccessorArgs<14>();
constexpr uint32_t gap_ticks = get_compile_time_arg_val(13);  // before each outproj release: the units' time in P3

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const uint32_t land = get_arg_val<uint32_t>(1);
    const uint32_t counter = get_arg_val<uint32_t>(2);
#if defined(COMPILE_FOR_BRISC)
    const uint32_t instance_addr = land + 2 * slot_bytes;
#else
    const uint32_t instance_addr = land + 2 * slot_bytes + 16;
#endif
    const uint32_t e0 = *word(instance_addr);
    constexpr uint32_t route_arg = 11;
    size_t connection_arg = route_arg + 2 + 2 * get_arg_val<uint32_t>(route_arg + 1);
    Sender<devices, topology> tx;
    tx.range = 0;
    tx.open(rank, route_arg, connection_arg);
    auto mine = [&](uint32_t k) { return land + ((e0 + k) & 1) * slot_bytes + rank * stride; };
#if defined(COMPILE_FOR_BRISC)
    const Rect grid = rect_arg(5);
    const Flag release(release_sem);
    const Flag ext(ext_sem);
    const Flag go(go_sem);
    fused_started::Started{get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4)}.begin_and_wait(raisers);
    volatile tt_l1_ptr uint32_t* tl = word(get_write_ptr(timeline_cb));
    tl[0] = get_timestamp_32b();
    uint32_t posted = 0;
    for (uint32_t it = 0; it < iterations; ++it) {
        const uint32_t g = 2 * it;
        volatile tt_l1_ptr uint32_t* m = tl + 1 + 4 * it;
        if constexpr (gap_ticks > 0) {
            const uint32_t t0 = get_timestamp_32b();
            while (get_timestamp_32b() - t0 < gap_ticks) {
            }
        }
        m[0] = get_timestamp_32b();
        release.cast(grid, g + 1);
        posted += posts_out;
        ext.wait(posted);
        m[1] = get_timestamp_32b();
        *word(go.addr) = it + 1;
        tx.gather(mine(it), bytes, mine(it), counter);
        noc_semaphore_wait_min(word(counter), (e0 + it + 1) * (devices - 1));
        m[2] = get_timestamp_32b();
        release.cast(grid, g + 2);
        posted += posts_sum;
        ext.wait(posted);
        m[3] = get_timestamp_32b();
    }
    // the instance word the next launch's cores read at their start: advanced before the final release
    *word(instance_addr) = e0 + iterations;
    release.cast(grid, 2 * iterations + 1);
    noc_async_write_barrier();
    noc_async_write(
        get_write_ptr(timeline_cb),
        TensorAccessor(timeline_args, get_arg_val<uint32_t>(10)).get_noc_addr(0),
        4 * (1 + 4 * iterations));
    noc_async_write_barrier();
#else
    const uint32_t go_addr = get_semaphore(go_sem);
    for (uint32_t k = 0; k < iterations; ++k) {
        noc_semaphore_wait_min(word(go_addr), k + 1);
        tx.gather(mine(k), bytes, mine(k), counter);
    }
#endif
    tx.close();
    noc_async_full_barrier();
#if !defined(COMPILE_FOR_BRISC)
    *word(instance_addr) = e0 + iterations;
#endif
}
