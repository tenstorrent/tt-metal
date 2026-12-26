// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows_attend hub reader: the queries, row t = head x MAX_ROWS + r (the second half of the sparse query's row;
// rows r >= R are zeros), and the arrivals of the parts' peaks and weight sums.
// Compile-time args: 0 rows R, 1 parts, 2 rows of the sparse query's tile, accessor (query).  Runtime arg: 0 its
// address.

#include "api/dataflow/dataflow_api.h"
#include "attend.h"

using namespace attend;

constexpr uint32_t rows = get_compile_time_arg_val(0), parts = get_compile_time_arg_val(1);
constexpr uint32_t stride = get_compile_time_arg_val(2);
constexpr auto query_args = TensorAccessorArgs<3>();

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

void kernel_main() {
    const auto query = TensorAccessor(query_args, get_arg_val<uint32_t>(0));
    cb_reserve_back(CB_QROWS, DIM_TILES);
    const uint32_t to = get_write_ptr(CB_QROWS);
    for (uint32_t h = 0; h < HEADS; ++h) {
        for (uint32_t r = 0; r < rows; ++r) {
            noc_async_read(
                query.get_noc_addr(h * stride + r, HALF_BYTES), to + (h * MAX_ROWS + r) * HALF_BYTES, HALF_BYTES);
        }
    }
    for (uint32_t t = 0; t < 32; ++t) {
        if (t < QUERIES && t % MAX_ROWS < rows) {
            continue;
        }
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), to + t * HALF_BYTES, HALF_BYTES);
    }
    noc_async_read_barrier();
    cb_push_back(CB_QROWS, DIM_TILES);

    // the fold tiles' rows past the parts, up to a whole group of four
    const auto pad = [&](uint32_t cb, uint32_t value) {
        for (uint32_t row = parts; row & 3; ++row) {
            for (uint32_t t = 0; t < QUERIES; ++t) {
                words(get_write_ptr(cb) + (row >> 5) * T32)[element(row & 31, t)] = value;
            }
        }
        invalidate_l1_cache();
    };
    pad(CB_PEAKS, NO_PEAK);
    pad(CB_SUMS, 0);
    constexpr uint32_t tiles = (parts + 31) / 32;
    noc_semaphore_wait_min(words(get_semaphore(SEM_PEAKS)), parts);
    cb_reserve_back(CB_PEAKS, tiles);
    cb_push_back(CB_PEAKS, tiles);
    noc_semaphore_wait_min(words(get_semaphore(SEM_SUMS)), parts);
    cb_reserve_back(CB_SUMS, tiles);
    cb_push_back(CB_SUMS, tiles);
}
