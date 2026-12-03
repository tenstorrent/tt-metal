// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Untilize of the rows in use (tt/hy4/shared_experts.py), writer: per unit the compute kernel packed (a column block
// of `block` tiles of one tile row), 32 row segments of block * 64 bytes to the row-major output (page = row: bank
// row % 8 at (row / 8) * row_bytes, the block at its column offset). The first unit and the number of units come
// from the page the reader pushes before any tile. With USE_COUNTS only the rows some local expert's region uses
// ([region, region + count)) are written: the padding rows of a region are read by nobody.
//
// compile-time args: [cb_out, cb_param, block, row_bytes, blocks, cb_scratch, local, experts_page, USE_COUNTS]
// common runtime args: [output, counts, region offsets, expert table] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_param = get_compile_time_arg_val(1);
    constexpr uint32_t block = get_compile_time_arg_val(2);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t blocks = get_compile_time_arg_val(4);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(5);
    constexpr uint32_t local = get_compile_time_arg_val(6);
    constexpr uint32_t experts_page = get_compile_time_arg_val(7);
    constexpr bool use_counts = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t TILE_ROWS = 32;
    constexpr uint32_t block_bytes = block * 64;  // a tile's row: 32 bf16
    static_assert(row_bytes % 64 == 0 && row_bytes == blocks * block_bytes && experts_page % 64 == 0);

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);

    cb_wait_front(cb_param, 1);
    volatile tt_l1_ptr uint32_t* param = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_param));
    const uint32_t u0 = param[0];
    const uint32_t count = param[1];
    if (count == 0) {
        return;
    }

    volatile tt_l1_ptr uint32_t* counts = nullptr;
    volatile tt_l1_ptr uint32_t* regions = nullptr;
    uint32_t base = 0;
    bool table_ok = false;
    if constexpr (use_counts) {
        // L1 scratch (this kernel's own), 64-byte aligned: [counts page][region offsets page][expert table, 64 B]
        const uint32_t l1 = (get_write_ptr(cb_scratch) + 63) & ~63u;
        noc_async_read(get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(1)), l1, experts_page);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(2)), l1 + experts_page, experts_page);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(3)), l1 + 2 * experts_page, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        regions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + experts_page);
        base = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + 2 * experts_page);
        table_ok = base + local <= experts_page / 4;
    }

    uint32_t mask_row = 0xFFFFFFFFu;
    uint32_t mask = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t u = u0 + i;
        const uint32_t tile_row = u / blocks;
        const uint32_t col_off = (u % blocks) * block_bytes;
        if constexpr (use_counts) {
            if (tile_row != mask_row) {
                mask_row = tile_row;
                mask = 0;
                if (table_ok) {
                    const uint32_t lo = tile_row * TILE_ROWS;
                    const uint32_t hi = lo + TILE_ROWS;
                    for (uint32_t e = base; e < base + local; ++e) {
                        const uint32_t n = counts[e];
                        if (n == 0) {
                            continue;
                        }
                        const uint32_t a = regions[e];
                        const uint32_t b = a + n;
                        const uint32_t s = a > lo ? a : lo;
                        const uint32_t t = b < hi ? b : hi;
                        if (s < t) {
                            const uint32_t upper = (t - lo == 32) ? 0xFFFFFFFFu : ((1u << (t - lo)) - 1u);
                            const uint32_t lower = (1u << (s - lo)) - 1u;
                            mask |= upper & ~lower;
                        }
                    }
                }
            }
        }
        cb_wait_front(cb_out, block);
        const uint32_t l1 = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < TILE_ROWS; ++j) {
            if ((mask >> j) & 1u) {
                const uint32_t row = tile_row * TILE_ROWS + j;
                noc_async_write(
                    l1 + j * block_bytes,
                    get_noc_addr_from_bank_id<true>(row % BANKS, out_addr + (row / BANKS) * row_bytes + col_off),
                    block_bytes);
            }
        }
        noc_async_writes_flushed();  // the unit's L1 has been read out: the compute kernel's again after the pop
        cb_pop_front(cb_out, block);
    }
    noc_async_write_barrier();
}
