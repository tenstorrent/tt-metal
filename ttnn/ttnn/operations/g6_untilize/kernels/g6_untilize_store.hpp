// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// store_row_block: write the valid rows of one row-major block slot (rows of `row_stride` bytes, the
// layout pack_untilize and gather_row_block both produce) to the ROW_MAJOR output, whatever its placement.
//
// Not dataflow_kernel_lib::write_sticks_after_untilize: that helper maps block row i to output page
// start + i, one page per row. The output here may be
//   - sharded (legacy WIDTH/BLOCK or ND): a row spans pages_per_row pages of page_elems elements, and a
//     column chunk can cross page boundaries, and
//   - padded in the row dimension (an ND-sharded input written to an interleaved output keeps the input's
//     padded height), so logical row (b, h) lives at page row b * out_rows_per_image + h.
// A gather_rows-style helper with a (row -> page, offset) map would close the gap.
//
// The caller owns the CB wait/pop; the store write-barriers before it returns, so the slot is free after.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace g6_untilize {

// CT args [offset, offset + 6) of every writer.
template <uint32_t offset>
struct StoreArgs {
    // Logical rows per image (input's H): the row index space of the blocks.
    static constexpr uint32_t rows_per_image = get_compile_time_arg_val(offset + 0);
    // Page rows per image of the output (its padded H).
    static constexpr uint32_t out_rows_per_image = get_compile_time_arg_val(offset + 1);
    static constexpr uint32_t page_elems = get_compile_time_arg_val(offset + 2);
    static constexpr uint32_t pages_per_row = get_compile_time_arg_val(offset + 3);
    static constexpr uint32_t elem_bytes = get_compile_time_arg_val(offset + 4);
    // 1: block rows map to consecutive output pages (interleaved / height-sharded, no row padding).
    static constexpr bool contiguous_rows = get_compile_time_arg_val(offset + 5) != 0;
    static constexpr uint32_t next_ct_arg = offset + 6;
};

// Write rows [g0, g0 + num_rows) (logical row index over all images), columns [col0, col0 + num_cols),
// from l1_block (row i at l1_block + i * row_stride_bytes, column col0 at its start).
template <typename S, typename Accessor>
FORCE_INLINE void store_row_block(
    const Accessor& output,
    uint32_t l1_block,
    uint32_t row_stride_bytes,
    uint32_t g0,
    uint32_t num_rows,
    uint32_t col0,
    uint32_t num_cols) {
    const uint32_t chunk_bytes = num_cols * S::elem_bytes;
    if constexpr (S::pages_per_row == 1 && S::contiguous_rows) {
        const uint32_t col_byte0 = col0 * S::elem_bytes;
        for (uint32_t i = 0; i < num_rows; ++i) {
            noc_async_write(l1_block, output.get_noc_addr(g0 + i, col_byte0), chunk_bytes);
            l1_block += row_stride_bytes;
        }
    } else {
        uint32_t b = g0 / S::rows_per_image;
        uint32_t h = g0 - b * S::rows_per_image;
        const uint32_t first_page = col0 / S::page_elems;
        const uint32_t first_off = col0 - first_page * S::page_elems;
        const uint32_t col_end = col0 + num_cols;
        for (uint32_t i = 0; i < num_rows; ++i) {
            const uint32_t page_row = (b * S::out_rows_per_image + h) * S::pages_per_row;
            uint32_t src = l1_block;
            uint32_t c = col0;
            uint32_t p = first_page;
            uint32_t off = first_off;
            while (c < col_end) {
                uint32_t n = S::page_elems - off;
                if (n > col_end - c) {
                    n = col_end - c;
                }
                noc_async_write(src, output.get_noc_addr(page_row + p, off * S::elem_bytes), n * S::elem_bytes);
                src += n * S::elem_bytes;
                c += n;
                ++p;
                off = 0;
            }
            l1_block += row_stride_bytes;
            if (++h == S::rows_per_image) {
                h = 0;
                ++b;
            }
        }
    }
    noc_async_write_barrier();
}

}  // namespace g6_untilize
