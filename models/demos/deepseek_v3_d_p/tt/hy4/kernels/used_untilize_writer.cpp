// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Untilize of the rows in use (tt/hy4/shared_experts.py), writer: per tile row the compute kernel packed, 32 rows of
// `row_bytes` to the row-major output (page = row: bank row % 8 at (row / 8) * row_bytes). The first tile row and
// the number of tile rows come from the page the reader pushes before any tile.
//
// compile-time args: [cb_out, cb_param, tiles_per_row, row_bytes];  common runtime arg: [output address]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_param = get_compile_time_arg_val(1);
    constexpr uint32_t tiles_per_row = get_compile_time_arg_val(2);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t TILE_ROWS = 32;
    static_assert(row_bytes % 64 == 0);

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);

    cb_wait_front(cb_param, 1);
    volatile tt_l1_ptr uint32_t* param = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_param));
    const uint32_t row0 = param[0];
    const uint32_t count = param[1];

    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_out, tiles_per_row);
        const uint32_t l1 = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < TILE_ROWS; ++j) {
            const uint32_t row = (row0 + i) * TILE_ROWS + j;
            noc_async_write(
                l1 + j * row_bytes,
                get_noc_addr_from_bank_id<true>(row % BANKS, out_addr + (row / BANKS) * row_bytes),
                row_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, tiles_per_row);
    }
}
