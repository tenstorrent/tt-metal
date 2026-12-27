// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_rows hub (NCRISC backward, BRISC forward on the device line, row_ccl's landing slots and call counters): two
// rounds.  0: this device's embedding rows, packed by both RISCs from the host's row-major pages, to every device, and
// every device's to the workers.  1: the workers' statistics, whose sums over the mesh give the scales
// (hub_compute.cpp) for the workers.  Compile-time args: accessors (embedding rows, ones).  Runtime args: 0 rank, 1
// embedding rows, 2 ones, 3 slots, 4 slot stride, 5-6 arrival counters (per parity), 7 call counter, 8 started count, 9
// started calls, 10-13 the workers' NoC rectangle, then the fabric connection.

#include "../../row_ccl/kernels/row_ccl.h"
#include "../../kernels/started.h"
#include "../../kernels/settle.h"
#include "ple_rows.h"

using namespace ple_rows;

constexpr auto rows_args = TensorAccessorArgs<0>();
constexpr auto ones_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
constexpr uint32_t connection_args = 14;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
FORCE_INLINE uint64_t here(uint32_t addr) { return get_noc_addr(my_x[noc_index], my_y[noc_index], addr); }

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), stride = get_arg_val<uint32_t>(4);
    const uint32_t call = read_call_counter(get_arg_val<uint32_t>(7));
    const auto landing = [&](uint32_t round) {
        return get_arg_val<uint32_t>(3) + ((call + round) & 1) * DEVICES * stride;
    };
    const auto counter = [&](uint32_t round) { return get_arg_val<uint32_t>(5 + ((call + round) & 1)); };
    volatile tt_l1_ptr uint32_t* packed = words(get_semaphore(SEM_PACKED));
    volatile tt_l1_ptr uint32_t* count = words(get_semaphore(SEM_COUNT));
    const uint32_t own = landing(0) + rank * stride, own_stats = landing(1) + rank * stride;

#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t first = ROWS / 2, stage_cb = CB_ROWS_B;
#else
    constexpr uint32_t first = 0, stage_cb = CB_ROWS_N;
    cb_reserve_back(CB_ONES, 1);
    // a row of WORKERS ones: the statistics' tiles hold leftovers of other programs below the workers' rows
    noc_async_read(
        TensorAccessor(ones_args, get_arg_val<uint32_t>(2)).get_noc_addr(PAGE_WORKERS), get_write_ptr(CB_ONES), T16);
#endif
    constexpr uint32_t row_bytes = WORKERS * 2 * ROW16;
    const auto rows = TensorAccessor(rows_args, get_arg_val<uint32_t>(1));
    const uint32_t stage = get_write_ptr(stage_cb);
    for (uint32_t r = 0; r < ROWS / 2; ++r) {
        noc_async_read(rows.get_noc_addr(first + r), stage + r * row_bytes, row_bytes);
    }
    size_t connection_arg = connection_args;
    LineSender line;
    line.open<DEVICES>(rank, connection_arg);
    noc_async_read_barrier();
    for (uint32_t r = 0; r < ROWS / 2; ++r) {
        for (uint32_t half = 0; half < 2 * WORKERS; ++half) {
            noc_async_read(
                here(stage + r * row_bytes + half * ROW16), own + half * HALF16 + (first + r) * ROW16, ROW16);
        }
    }
    noc_async_read_barrier();
    noc_semaphore_inc(here(get_semaphore(SEM_PACKED)), 1);
    noc_semaphore_wait_min(packed, 2);
    if (line.has_peers) {
        multicast_packets<SLICE_BYTES>(line, own, own, counter(0));
    }

#if defined(COMPILE_FOR_BRISC)
    noc_semaphore_wait_min(count, WORKERS);
    if (line.has_peers) {
        multicast_packets<STATS_BYTES>(line, own_stats, own_stats, counter(1));
    }
    line.close();
    noc_async_full_barrier();
    noc_semaphore_inc(here(get_semaphore(SEM_SENT)), 1);
    noc_async_atomic_barrier();
#else
    cb_push_back(CB_ONES, 1);
    const uint32_t flag = get_semaphore(SEM_FLAG);
    const auto cast = [&](uint32_t from, uint32_t to, uint32_t bytes) {
        const uint32_t x0 = get_arg_val<uint32_t>(10), y0 = get_arg_val<uint32_t>(11);
        const uint32_t x1 = get_arg_val<uint32_t>(12), y1 = get_arg_val<uint32_t>(13);
        noc_async_write_barrier();
        noc_async_write_multicast(
            from,
            noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, to) : get_noc_multicast_addr(x1, y1, x0, y0, to),
            bytes,
            WORKERS);
    };
    const auto set_flag = [&](uint32_t value) {
        words(flag)[0] = value;
        settle(flag);
        cast(flag, flag, 4);
        noc_async_writes_flushed();
    };
    fused_started::Started{get_arg_val<uint32_t>(8), get_arg_val<uint32_t>(9)}.begin_and_wait(WORKERS);
    const uint32_t land = get_write_ptr(CB_E);
    cast(own, land + rank * SLICE_BYTES, SLICE_BYTES);
    wait_peers<DEVICES>(counter(0), call);
    for (uint32_t q = 0; q < DEVICES; ++q) {
        if (q != rank) {
            cast(landing(0) + q * stride, land + q * SLICE_BYTES, SLICE_BYTES);
        }
    }
    set_flag(1);

    noc_semaphore_wait_min(count, WORKERS);
    if (line.has_peers) {
        multicast_packets<STATS_BYTES>(line, own_stats, own_stats, counter(1));
    }
    wait_peers<DEVICES>(counter(1), call + 1);
    cb_reserve_back(CB_STATS, QUANTITIES * DEVICES);
    const uint32_t tiles = get_write_ptr(CB_STATS);
    for (uint32_t q = 0; q < QUANTITIES; ++q) {
        for (uint32_t d = 0; d < DEVICES; ++d) {  // worker i's run is row i of a tile's left faces
            const uint32_t from = landing(1) + d * stride + q * WORKERS * STAT_RUN,
                           tile = tiles + (q * DEVICES + d) * T32;
            noc_async_read(here(from), tile, FACE32);
            noc_async_read(here(from + FACE32), tile + 2 * FACE32, WORKERS * STAT_RUN - FACE32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_STATS, QUANTITIES * DEVICES);
    cb_wait_front(CB_SCALES, 2);
    const uint32_t scales = get_write_ptr(CB_LAND);
    for (uint32_t i = 0; i < 2; ++i) {
        cast(get_read_ptr(CB_SCALES) + i * T32, scales + i * STAT_RUN, STAT_RUN);
    }
    set_flag(2);
    cb_pop_front(CB_SCALES, 2);
    line.close();
    noc_async_full_barrier();
    noc_semaphore_wait_min(words(get_semaphore(SEM_SENT)), 1);
    write_call_counter(get_arg_val<uint32_t>(7), call + ROUNDS);
#endif
}
