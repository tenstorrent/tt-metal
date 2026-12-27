// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mix worker j, BRISC: its gamma-scaled tiles and row sums to the hub, then tile column j of the output (rows past
// the valid ones zero).
// Compile-time args: 0 rows, accessor (output).
// Runtime args: 0 j, 1 output, 2-3 hub NoC, 4 rank, 5 the output's first row (past 0: the other rows stay).

#include "api/dataflow/dataflow_api.h"
#include "mtp_mix.h"
#include "../../kernels/settle.h"

using namespace mtp_mix;

constexpr uint32_t rows = get_compile_time_arg_val(0), GROUPS = groups_of(rows);
constexpr auto out_args = TensorAccessorArgs<1>();
constexpr uint32_t row_bytes = rows * 32;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

void kernel_main() {
    const uint32_t j = get_arg_val<uint32_t>(0), rank = get_arg_val<uint32_t>(4);
    const uint32_t hx = get_arg_val<uint32_t>(2), hy = get_arg_val<uint32_t>(3);
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1));
    const uint32_t scratch = get_write_ptr(CB_SCRATCH) + 1024;
    const uint32_t zeros = scratch + 64;
    for (uint32_t w = 0; w < 2 * FACE16 / 4; ++w) {
        words(zeros)[w] = 0;
    }
    invalidate_l1_cache();

    const uint32_t land = get_write_ptr(CB_LAND), stats = get_write_ptr(CB_STATS);
    noc_semaphore_wait_min(words(get_semaphore(SEM_FLAG)), 1);
    cb_wait_front(CB_Y, GROUPS);
    const uint32_t y = get_read_ptr(CB_Y);
    for (uint32_t g = 0; g < GROUPS; ++g) {
        noc_async_write(
            y + g * PIECE16, get_noc_addr(hx, hy, land + (g * DEVICES + rank) * SLICE_BYTES + j * PIECE16), PIECE16);
    }
    cb_wait_front(CB_SUMS, 2);
    invalidate_l1_cache();
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t tile = get_read_ptr(CB_SUMS) + i * PIECE32;
        for (uint32_t r = 0; r < TILE_ROWS; ++r) {
            words(scratch)[i * TILE_ROWS + r] = words(tile)[r * 16];
        }
    }
    settle(scratch + (2 * TILE_ROWS - 1) * 4);
    // row j of a 32 x 32 tile
    noc_async_write(scratch, get_noc_addr(hx, hy, stats + (j < 16 ? j : j + 16) * 64), SUM_BYTES);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(SEM_COUNT)), 1);
    cb_pop_front(CB_Y, GROUPS);
    cb_pop_front(CB_SUMS, 2);

    const uint32_t first = get_arg_val<uint32_t>(5);
    for (uint32_t b = 0; first == 0 && b < BRANCHES; ++b) {
        const uint64_t page = out.get_noc_addr(b * WORKERS + j);
        noc_async_write(zeros, page + row_bytes, FACE16 - row_bytes);
        noc_async_write(zeros, page + FACE16 + row_bytes, FACE16 - row_bytes);
        noc_async_write(zeros, page + 2 * FACE16, 2 * FACE16);
    }
    constexpr uint32_t tiles = GROUPS - 1;
    cb_wait_front(CB_OUT, tiles);
    const uint32_t rd = get_read_ptr(CB_OUT);
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        const uint64_t page = out.get_noc_addr(b * WORKERS + j) + first * 32;
        const uint32_t src = rd + (rows == 1 ? b * 32 : b * PIECE16);
        noc_async_write(src, page, row_bytes);
        noc_async_write(src + HALF16, page + FACE16, row_bytes);
    }
    noc_async_full_barrier();
    cb_pop_front(CB_OUT, tiles);
}
