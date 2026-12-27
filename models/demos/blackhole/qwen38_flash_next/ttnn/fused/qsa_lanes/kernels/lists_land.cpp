// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes select, landing core g (lists.h, NCRISC): the four lists of each of its rows; without a row it only counts
// the call. Compile-time args: none.  Runtime args: 0 rank, 1 landing addresses, 2-4 lane_ccl's counters, 5-6 the first
// hub's NoC (x, y), 7 its started count, 8 its first row in the lane, 9 the lane's cores (0: no row), 10.. their NoC
// (x, y): a quarter for each device's list.
#include "../../kernels/settle.h"
#include "../../lane_ccl/kernels/lane_ccl.h"
#include "lists.h"

void kernel_main() {
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7)), 1);
    const uint32_t rank = get_arg_val<uint32_t>(0), row = get_arg_val<uint32_t>(8), cores = get_arg_val<uint32_t>(9);
    Counters counters;
    counters.load(2);
    const uint32_t call = counters.call();
    if (cores != 0) {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_PIECES)), LAND_ROWS * PACKERS * 2);
    }
    counters.wait(call, devices - 1);
    if (cores != 0) {
        invalidate_l1_cache();
        const uint32_t land = get_write_ptr(CB_LAND);
        const auto core = [&](uint32_t i, uint32_t addr) {
            return get_noc_addr(get_arg_val<uint32_t>(10 + 2 * i), get_arg_val<uint32_t>(11 + 2 * i), addr);
        };
        for (uint32_t r = 0; r < LAND_ROWS; ++r) {
            const uint32_t counts = land + LAND_ROWS * LIST_BYTES + r * 16;
            const uint32_t* lists[DEVICES];
            for (uint32_t d = 0; d < DEVICES; ++d) {
                lists[d] = reinterpret_cast<const uint32_t*>(
                    (d == rank ? land : landing_slot(get_arg_val<uint32_t>(1), call, d)) + r * LIST_BYTES);
            }
            uint32_t taken[DEVICES];
            taken_of(lists, taken);
            for (uint32_t d = 0; d < DEVICES; ++d) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts)[d] = taken[d];
            }
            settle(counts + (DEVICES - 1) * 4);
            const uint32_t to = land + (row + r) * ROW_BYTES;
            // one by one: multicasts of several landing cores into one rectangle block each other
            for (uint32_t i = 0; i < cores; ++i) {
                const uint32_t d = i * DEVICES / cores;
                noc_async_write(counts, core(i, to), 16);
                if (taken[d] != 0) {
                    noc_async_write(
                        reinterpret_cast<uint32_t>(lists[d]),
                        core(i, to + 64 + d * LIST_BYTES),
                        (taken[d] * 4 + 15) & ~15u);
                }
            }
            noc_async_write_barrier();
            for (uint32_t i = 0; i < cores; ++i) {
                noc_semaphore_inc(core(i, get_semaphore(SEM_ROW + row + r)), 1);
            }
        }
    }
    counters.step(call);
    noc_async_full_barrier();
}
