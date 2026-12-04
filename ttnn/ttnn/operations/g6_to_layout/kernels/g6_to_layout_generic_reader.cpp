// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// generic_relayout reader (see g6_to_layout_generic.hpp).
//   TILE input: one read per tile page of the unit into cb_in, one barrier, one push.
//   ROW_MAJOR input (to_tile): one read per row piece into the bounce area, one barrier; the RISC fills
//   the unit's padded tiles with pad_word and moves each piece's face-row runs into the tiles; one push.
// No kernel_lib helper assembles tiles from arbitrary row pages on the RISC (tilize_helpers_dataflow
// expects whole stick-aligned rows of a 2-byte dtype), so the assembly is raw dataflow.

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_generic.hpp"

using namespace g6_generic;

void kernel_main() {
    constexpr bool to_tile = get_compile_time_arg_val(next_ct_arg + 0) != 0;
    constexpr uint32_t cb_in = get_compile_time_arg_val(next_ct_arg + 1);
    constexpr uint32_t cb_bounce = get_compile_time_arg_val(next_ct_arg + 2);
    constexpr uint32_t pad_word = get_compile_time_arg_val(next_ct_arg + 3);
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(next_ct_arg + 4);
    constexpr uint32_t cb_page_bytes = get_compile_time_arg_val(next_ct_arg + 5);
    constexpr auto input_args = TensorAccessorArgs<next_ct_arg + 6>();

    const uint32_t unit_begin = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);
    const auto input = TensorAccessor(input_args, get_common_arg_val<uint32_t>(0), in_page_bytes);
    const uint32_t bounce_base = (get_write_ptr(cb_bounce) + PIECE_ALIGN - 1) & ~(PIECE_ALIGN - 1);

    for (uint32_t u = unit_begin; u < unit_begin + unit_count; ++u) {
        const Unit x = unit_of(u);
        cb_reserve_back(cb_in, block_tiles);
        const uint32_t tiles = get_write_ptr(cb_in);
        if constexpr (!to_tile) {
            const uint32_t first = x.tile_row * tensor_cols_tiles + x.t0;
            for (uint32_t j = 0; j < x.tiles; ++j) {
                noc_async_read(input.get_noc_addr(first + j), tiles + j * cb_page_bytes, in_page_bytes);
            }
            noc_async_read_barrier();
        } else {
            uint32_t cursor = bounce_base;
            for_each_piece(x, [&](uint32_t, uint32_t c, uint32_t stop, uint32_t page, uint32_t offset) {
                const uint64_t src = input.get_noc_addr(page, offset);
                cursor = piece_slot(cursor, src);
                const uint32_t bytes = (stop - c) * elem_bytes;
                noc_async_read(src, cursor, bytes);
                cursor += bytes;
            });
            noc_async_read_barrier();
            invalidate_l1_cache();
            // Tiles holding padding: the last tile column when W % 32 != 0, every tile of a short tile-row.
            for (uint32_t j = 0; j < x.tiles; ++j) {
                if (x.live < TILE_HW || (x.t0 + j + 1) * TILE_HW > width) {
                    volatile tt_l1_ptr uint32_t* w =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles + j * rm_tile_bytes);
                    for (uint32_t i = 0; i < rm_tile_bytes / 4; ++i) {
                        w[i] = pad_word;
                    }
                }
            }
            cursor = bounce_base;
            for_each_piece(x, [&](uint32_t r, uint32_t c, uint32_t stop, uint32_t page, uint32_t offset) {
                cursor = piece_slot(cursor, input.get_noc_addr(page, offset));
                const uint32_t piece = cursor;
                for_each_run(x, r, c, stop, [&](uint32_t tile_off, uint32_t piece_off, uint32_t bytes) {
                    copy_bytes(tiles + tile_off, piece + piece_off, bytes);
                });
                cursor += (stop - c) * elem_bytes;
            });
        }
        cb_push_back(cb_in, block_tiles);
    }
}
