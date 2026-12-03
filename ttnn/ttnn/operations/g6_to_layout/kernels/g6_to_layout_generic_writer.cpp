// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// generic_relayout writer (see g6_to_layout_generic.hpp).
//   TILE output (to_tile): one write per tile page of the unit from cb_out, one flush, one pop.
//   ROW_MAJOR output: the RISC gathers each row piece's face-row runs from the unit's tiles into the
//   bounce area and writes the piece to its page; one flush (the bounce area is reused by the next
//   unit), one pop.

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_generic.hpp"

using namespace g6_generic;

void kernel_main() {
    constexpr bool to_tile = get_compile_time_arg_val(next_ct_arg + 0) != 0;
    constexpr uint32_t cb_out = get_compile_time_arg_val(next_ct_arg + 1);
    constexpr uint32_t cb_bounce = get_compile_time_arg_val(next_ct_arg + 2);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(next_ct_arg + 3);
    constexpr uint32_t cb_page_bytes = get_compile_time_arg_val(next_ct_arg + 4);
    constexpr auto output_args = TensorAccessorArgs<next_ct_arg + 5>();

    const uint32_t unit_begin = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);
    const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(0), out_page_bytes);
    const uint32_t bounce_base = (get_write_ptr(cb_bounce) + PIECE_ALIGN - 1) & ~(PIECE_ALIGN - 1);

    for (uint32_t u = unit_begin; u < unit_begin + unit_count; ++u) {
        const Unit x = unit_of(u);
        cb_wait_front(cb_out, block_tiles);
        const uint32_t tiles = get_read_ptr(cb_out);
        if constexpr (to_tile) {
            const uint32_t first = x.tile_row * tensor_cols_tiles + x.t0;
            for (uint32_t j = 0; j < x.tiles; ++j) {
                noc_async_write(tiles + j * cb_page_bytes, output.get_noc_addr(first + j), out_page_bytes);
            }
        } else {
            invalidate_l1_cache();
            uint32_t cursor = bounce_base;
            for_each_piece(x, [&](uint32_t r, uint32_t c, uint32_t stop, uint32_t page, uint32_t offset) {
                const uint64_t dst = output.get_noc_addr(page, offset);
                cursor = piece_slot(cursor, dst);
                const uint32_t piece = cursor;
                for_each_run(x, r, c, stop, [&](uint32_t tile_off, uint32_t piece_off, uint32_t bytes) {
                    copy_bytes(piece + piece_off, tiles + tile_off, bytes);
                });
                const uint32_t bytes = (stop - c) * elem_bytes;
                noc_async_write(piece, dst, bytes);
                cursor += bytes;
            });
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, block_tiles);
    }
    noc_async_write_barrier();
}
