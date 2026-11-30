// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Untilize of the gathered x and the chip-local dispatch of a sliced MoE layer in ONE program
// (tt/hy4/shared_experts.py untilize_gather_rows; the trim "xg"), writer. The reader and the compute kernel are the
// untilize's (used_untilize_reader.cpp with every tile row, used_untilize_compute.cpp): per tile row of x they hand
// this kernel 32 rows of `row_bytes`, the rows of the tokens 32 r .. 32 r + 31. This kernel writes each row to the
// rows of the chip's dispatch buffer [cap, hidden] (row-major: page = row) that shared_index.cpp gave the token's
// (token, pick) pairs; a row index of `cap` or more is a pick of another chip's expert: skipped; a token with no
// local pick (a padded token among them) is written nowhere. What shared_gather.cpp does from a row-major copy of x,
// without that copy: the same bytes at the same rows.
//
// The first tile row and the number of tile rows come from the page the reader pushes before any tile; the row-index
// pages of those tokens are read once, before the first tile row.
//
// compile-time args: [cb_out, cb_param, cb_scratch, tiles_per_row, row_bytes, topk, cap, index_page, max_tile_rows]
// common runtime args: [row index, dispatch buffer] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_param = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(2);
    constexpr uint32_t tiles_per_row = get_compile_time_arg_val(3);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t topk = get_compile_time_arg_val(5);
    constexpr uint32_t cap = get_compile_time_arg_val(6);
    constexpr uint32_t index_page = get_compile_time_arg_val(7);
    constexpr uint32_t max_tile_rows = get_compile_time_arg_val(8);
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t TILE_ROWS = 32;
    static_assert(row_bytes % 64 == 0 && index_page % 64 == 0 && topk * 4 <= index_page);

    const uint32_t index_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    cb_wait_front(cb_param, 1);
    volatile tt_l1_ptr uint32_t* param = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_param));
    const uint32_t row0 = param[0];
    const uint32_t count = param[1];
    if (count == 0 || count > max_tile_rows) {
        return;  // (no tile row: the compute kernel packs nothing; more than the scratch holds: the host's split is not
                 // this one)
    }

    // L1 scratch, 64-byte aligned: the row-index pages of this core's tokens
    const uint32_t l1 = (get_write_ptr(cb_scratch) + 63) & ~63u;
    const uint32_t t0 = row0 * TILE_ROWS;
    const uint32_t tokens = count * TILE_ROWS;
    for (uint32_t i = 0; i < tokens; ++i) {
        const uint32_t t = t0 + i;
        noc_async_read(
            get_noc_addr_from_bank_id<true>(t % BANKS, index_addr + (t / BANKS) * index_page),
            l1 + i * index_page,
            index_page);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_out, tiles_per_row);
        const uint32_t rows_l1 = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < TILE_ROWS; ++j) {
            volatile tt_l1_ptr uint32_t* rows =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + (i * TILE_ROWS + j) * index_page);
            for (uint32_t k = 0; k < topk; ++k) {
                const uint32_t row = rows[k];
                if (row < cap) {
                    noc_async_write(
                        rows_l1 + j * row_bytes,
                        get_noc_addr_from_bank_id<true>(row % BANKS, out_addr + (row / BANKS) * row_bytes),
                        row_bytes);
                }
            }
        }
        noc_async_write_barrier();  // the tile row's L1 is the compute kernel's again after the pop
        cb_pop_front(cb_out, tiles_per_row);
    }
}
