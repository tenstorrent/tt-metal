// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Untilize of the gathered x and the chip-local dispatch of a sliced MoE layer in ONE program
// (tt/hy4/shared_experts.py untilize_gather_rows; the trim "xg"), writer. The reader and the compute kernel are the
// untilize's (used_untilize_reader.cpp with every tile row, used_untilize_compute.cpp): per unit (a column block of
// `block` tiles of tile row r) they hand this kernel 32 row segments of block * 64 bytes, of the tokens
// 32 r .. 32 r + 31. This kernel writes each segment, at the block's column offset, to the rows of the chip's
// dispatch buffer [cap, hidden] (row-major: page = row) that shared_index.cpp gave the token's (token, pick) pairs;
// a row index of `cap` or more is a pick of another chip's expert: skipped; a token with no local pick is written
// nowhere. The same bytes at the same rows as shared_gather.cpp from a row-major copy of x.
//
// The first unit and the number of units come from the page the reader pushes before any tile; the row-index pages
// of the tokens of the tile rows the units span are read once, before the first unit.
//
// compile-time args: [cb_out, cb_param, cb_scratch, block, row_bytes, topk, cap, index_page, max_units, blocks,
//                     max_span]
// common runtime args: [row index, dispatch buffer] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_param = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(2);
    constexpr uint32_t block = get_compile_time_arg_val(3);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t topk = get_compile_time_arg_val(5);
    constexpr uint32_t cap = get_compile_time_arg_val(6);
    constexpr uint32_t index_page = get_compile_time_arg_val(7);
    constexpr uint32_t max_units = get_compile_time_arg_val(8);
    constexpr uint32_t blocks = get_compile_time_arg_val(9);
    constexpr uint32_t max_span = get_compile_time_arg_val(10);
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t TILE_ROWS = 32;
    constexpr uint32_t block_bytes = block * 64;  // a tile's row: 32 bf16
    static_assert(row_bytes % 64 == 0 && row_bytes == blocks * block_bytes);
    static_assert(index_page % 64 == 0 && topk * 4 <= index_page);

    const uint32_t index_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    cb_wait_front(cb_param, 1);
    volatile tt_l1_ptr uint32_t* param = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_param));
    const uint32_t u0 = param[0];
    const uint32_t count = param[1];
    if (count == 0 || count > max_units) {
        return;  // (no unit: the compute kernel packs nothing; more than the scratch holds: the host's split is not
                 // this one)
    }
    const uint32_t r0 = u0 / blocks;
    const uint32_t span = (u0 + count - 1) / blocks - r0 + 1;
    if (span > max_span) {
        return;
    }

    // L1 scratch, 64-byte aligned: the row-index pages of the tokens of the tile rows the units span
    const uint32_t l1 = (get_write_ptr(cb_scratch) + 63) & ~63u;
    const uint32_t t0 = r0 * TILE_ROWS;
    const uint32_t tokens = span * TILE_ROWS;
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
        const uint32_t u = u0 + i;
        const uint32_t tile_row = u / blocks;
        const uint32_t dst_base = out_addr + (u % blocks) * block_bytes;
        const uint32_t page_base = l1 + (tile_row - r0) * TILE_ROWS * index_page;
        cb_wait_front(cb_out, block);
        const uint32_t rows_l1 = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < TILE_ROWS; ++j) {
            volatile tt_l1_ptr uint32_t* rows =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page_base + j * index_page);
            const uint32_t src = rows_l1 + j * block_bytes;
            for (uint32_t k = 0; k < topk; ++k) {
                const uint32_t row = rows[k];
                if (row < cap) {
                    noc_async_write(
                        src,
                        get_noc_addr_from_bank_id<true>(row % BANKS, dst_base + (row / BANKS) * row_bytes),
                        block_bytes);
                }
            }
        }
        noc_async_writes_flushed();  // the unit's L1 has been read out: the compute kernel's again after the pop
        cb_pop_front(cb_out, block);
    }
    noc_async_write_barrier();
}
