// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding table untilize, writer (BRISC / NoC1): store_table_rows_block.
//
// Per block of up to block_units units (the reader's block): wait for their row-major chunks, write each valid
// table row's chunk (chunk_width_tiles * 64 B, clipped at the row's end) to its RM page at the chunk's column
// offset, one flush, pop. Rows past the table's last row (the padding of its last tile-row) are not written.
// No kernel_lib helper writes column chunks of RM pages through an interleaved accessor, so the writes are raw
// NoC writes through TensorAccessor.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_table_rows = get_compile_time_arg_val(0);
constexpr uint32_t chunk_width_tiles = get_compile_time_arg_val(1);
constexpr uint32_t width_chunks = get_compile_time_arg_val(2);
constexpr uint32_t block_units = get_compile_time_arg_val(3);
constexpr uint32_t row_page_bytes = get_compile_time_arg_val(4);  // the RM table's aligned page
constexpr uint32_t row_bytes = get_compile_time_arg_val(5);       // D * 2
constexpr auto rows_args = TensorAccessorArgs<6>();

constexpr uint32_t chunk_bytes = chunk_width_tiles * 32 * 2;

void kernel_main() {
    const uint32_t rows_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_begin = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);
    const uint32_t table_rows = get_arg_val<uint32_t>(3);

    const auto rows_acc = TensorAccessor(rows_args, rows_addr, row_page_bytes);
    for (uint32_t done = 0; done < num_units;) {
        const uint32_t left = num_units - done;
        const uint32_t units = left < block_units ? left : block_units;
        const uint32_t tiles = units * chunk_width_tiles;
        cb_wait_front(cb_table_rows, tiles);
        uint32_t l1 = get_read_ptr(cb_table_rows);
        for (uint32_t j = 0; j < units; ++j) {
            const uint32_t u = unit_begin + done + j;
            const uint32_t first_row = (u / width_chunks) * 32;
            const uint32_t col = (u % width_chunks) * chunk_bytes;
            const uint32_t room = row_bytes - col;
            const uint32_t bytes = room < chunk_bytes ? room : chunk_bytes;
            const uint32_t rows_left = table_rows - first_row;
            const uint32_t valid = rows_left < 32 ? rows_left : 32;
            for (uint32_t r = 0; r < valid; ++r) {
                noc_async_write(l1 + r * chunk_bytes, rows_acc.get_noc_addr(first_row + r, col), bytes);
            }
            l1 += 32 * chunk_bytes;  // one unit = 32 rows of chunk_bytes
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_table_rows, tiles);
        done += units;
    }
    noc_async_write_barrier();
}
