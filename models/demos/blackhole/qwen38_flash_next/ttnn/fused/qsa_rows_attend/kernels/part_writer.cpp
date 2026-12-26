// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows_attend part writer: tells the hub this core runs the program (its block table is zero), hands its multicasts
// (queries, peaks) to the
// compute, sends the part's peaks and weight sums to the hub and its weighted values, a tile per merge, to the merges.
// Compile-time arg: 0 the table's bytes.
// Runtime args: 0 part, 1-2 hub NoC, 3 the hub's started count, 4.. the DIM_TILES merges (NoC x, y).

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/started.h"
#include "attend.h"
#include "../../kernels/settle.h"

using namespace attend;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

FORCE_INLINE void landed(uint32_t semaphore, uint32_t cb, uint32_t tiles) {
    noc_semaphore_wait_min(words(get_semaphore(semaphore)), 1);
    cb_reserve_back(cb, tiles);
    cb_push_back(cb, tiles);
}

void kernel_main() {
    const uint32_t part = get_arg_val<uint32_t>(0), hub_x = get_arg_val<uint32_t>(1), hub_y = get_arg_val<uint32_t>(2);
    constexpr uint32_t table_bytes = get_compile_time_arg_val(0);
    for (uint32_t done = 0; done < table_bytes; done += MEM_ZEROS_SIZE) {
        const uint32_t left = table_bytes - done;
        noc_async_read(
            get_noc_addr(MEM_ZEROS_BASE),
            get_write_ptr(CB_TABLE) + done,
            left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    fused_started::Started{get_arg_val<uint32_t>(3), 0}.raise(hub_x, hub_y);
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
    // row `part` of the hub's fold tiles, query t in column t
    const auto to_hub = [&](uint32_t cb, uint32_t semaphore, uint32_t from) {
        const uint32_t at = get_write_ptr(cb) + (part >> 5) * T32 + element(part & 31, 0) * 4;
        noc_async_write(from, get_noc_addr(hub_x, hub_y, at), 16 * 4);
        noc_async_write(from + 16 * 4, get_noc_addr(hub_x, hub_y, at + FACE32), (QUERIES - 16) * 4);
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(semaphore)), 1);
    };
    landed(SEM_Q, CB_Q, DIM_TILES);
    cb_wait_front(CB_COUNT_W, 1);
    const uint32_t live = words(get_read_ptr(CB_COUNT_W))[0];
    cb_pop_front(CB_COUNT_W, 1);

    volatile tt_l1_ptr uint32_t* peaks = words(scratch);
    volatile tt_l1_ptr uint32_t* sums = words(scratch + QUERIES * 4 + 32);
    if (live != 0) {
        cb_wait_front(CB_S_TOKEN, 1);
        volatile tt_l1_ptr uint32_t* scores = words(get_write_ptr(CB_S));  // tile 0, held to the kernel's end
        for (uint32_t t = 0; t < QUERIES; ++t) {
            peaks[t] = scores[peak_element(t)];
        }
        cb_pop_front(CB_S_TOKEN, 1);
    } else {
        for (uint32_t t = 0; t < QUERIES; ++t) {
            peaks[t] = NO_PEAK;
            sums[t] = 0;
        }
    }
    settle(scratch + (QUERIES - 1) * 4);
    if (live == 0) {
        settle(scratch + QUERIES * 4 + 32 + (QUERIES - 1) * 4);
    }
    to_hub(CB_PEAKS, SEM_PEAKS, scratch);
    const auto to_merge = [&](uint32_t j, uint32_t from) {
        const uint32_t x = get_arg_val<uint32_t>(4 + 2 * j), y = get_arg_val<uint32_t>(5 + 2 * j);
        noc_async_write(from, get_noc_addr(x, y, get_write_ptr(CB_LAND) + part * T16), T16);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(SEM_O)), 1);
    };
    landed(SEM_PEAK, CB_PEAK, 1);
    if (live != 0) {
        const uint32_t values = get_read_ptr(CB_O);
        for (uint32_t j = 0; j < DIM_TILES; ++j) {
            cb_wait_front(CB_O, j + 1);
            to_merge(j, values + j * T16);
        }
        cb_wait_front(CB_L, 1);
        volatile tt_l1_ptr uint32_t* column = words(get_read_ptr(CB_L));
        for (uint32_t t = 0; t < QUERIES; ++t) {
            sums[t] = column[element(t, 0)];
        }
        settle(scratch + QUERIES * 4 + 32 + (QUERIES - 1) * 4);
        to_hub(CB_SUMS, SEM_SUMS, scratch + QUERIES * 4 + 32);
        noc_async_full_barrier();
        cb_pop_front(CB_L, 1);
        cb_pop_front(CB_O, DIM_TILES);
    } else {
        // no entry here: zeros, so that the merges and the hub fold every part alike
        const uint32_t values = get_write_ptr(CB_O);
        for (uint32_t done = 0; done < T16; done += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), values + done, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < DIM_TILES; ++j) {
            to_merge(j, values);
        }
        to_hub(CB_SUMS, SEM_SUMS, scratch + QUERIES * 4 + 32);
        noc_async_full_barrier();
    }
}
