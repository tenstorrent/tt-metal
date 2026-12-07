// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_triu writer (BRISC / NoC1).
//
// Block operations (op_design.md Block schedule):
//   prepare_zero_page          : once per kernel, one +0.0 page in cb_zero_tile (never popped)
//   store_zero_tiles_block     : every writer-owned zero-class entry of the block is written from that
//                                page, issued BEFORE waiting on the reader (stall shadow)
//   store_nonzero_tiles_block  : one cb_wait_front(block_tiles), a write per writer-owned keep/edge slot,
//                                one noc_async_writes_flushed, one cb_pop_front(block_tiles)
//   noc_async_write_barrier once at kernel end.
// R2: ownership of each zero / keep-edge tile is g6_triu::reader_owns (shared with the reader); tiles the
// reader owns are skipped here. With EdgeMask::Owner the writer clears its own edge tiles before writing;
// with EdgeMask::Split it clears and writes only the second half page (rows 16-31) of every edge tile.
//
// Raw dataflow for the DRAM page loop: no kernel_lib helper writes interleaved pages by a computed
// page list with a per-tile class source (op_design.md "Helpers considered and rejected").

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "g6_triu_tile_class.hpp"

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_zero_tile = get_compile_time_arg_val(1);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t tensor_w_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_h_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t tile_stride = get_compile_time_arg_val(5);  // list stride: num_cores (cyclic) or 1 (contiguous)
    constexpr uint32_t page_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t reader_zero_num = get_compile_time_arg_val(7);
    constexpr uint32_t reader_nz_num = get_compile_time_arg_val(8);
    constexpr uint32_t share_den = get_compile_time_arg_val(9);
    constexpr auto edge_mask = static_cast<g6_triu::EdgeMask>(get_compile_time_arg_val(10));
    constexpr uint32_t elem_bits = get_compile_time_arg_val(11);
    constexpr uint32_t data_offset = get_compile_time_arg_val(12);
    constexpr bool row_split = get_compile_time_arg_val(13) != 0;
    constexpr auto output_args = TensorAccessorArgs<14>();
    using Fmt = g6_triu::TileFmt<elem_bits, data_offset>;
    static_assert(Fmt::page_bytes == page_bytes, "tile format does not match the page size");
    constexpr bool split_edges = edge_mask == g6_triu::EdgeMask::Split;
    constexpr bool needs_zero_page = reader_zero_num < share_den || split_edges;  // zero tiles / zero faces
    constexpr bool writes_nz = reader_nz_num < share_den || split_edges;

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const int32_t d = static_cast<int32_t>(get_common_arg_val<uint32_t>(1));
    const uint32_t split = get_common_arg_val<uint32_t>(2);  // row-split threshold (row_split plans only)
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t core_tiles = get_arg_val<uint32_t>(1);
    const uint32_t walk_rot = get_arg_val<uint32_t>(2);  // R3 bank-stagger start (host: BANK_STAGGER)

    const auto output_accessor = TensorAccessor(output_args, output_addr, page_bytes);

    // prepare_zero_page (only when the writer owns some zero writes)
    uint32_t zero_page_addr = 0;
    if constexpr (needs_zero_page) {
        dataflow_kernel_lib::prepare_zero_tile<cb_zero_tile>();
        cb_wait_front(cb_zero_tile, 1);
        zero_page_addr = get_read_ptr(cb_zero_tile);
    }

    g6_triu::Walk cursor =
        g6_triu::make_walk<tensor_w_tiles, tensor_h_tiles, tile_stride>(first_tile, walk_rot, core_tiles);
    uint32_t zero_idx = 0;  // per-class ownership counters (same walk as the reader)
    uint32_t nz_idx = 0;

    for (uint32_t m0 = 0; m0 < core_tiles; m0 += block_tiles) {
        const uint32_t n = (core_tiles - m0) < block_tiles ? (core_tiles - m0) : block_tiles;  // ragged in work only
        const g6_triu::Walk block_start = cursor;

        // store_zero_tiles_block (independent of the reader: source is the core-local zero page)
        bool any_nonzero = false;
        for (uint32_t s = 0; s < n; ++s) {
            if (g6_triu::classify(g6_triu::tile_delta<row_split>(cursor, d, split)) == g6_triu::TileClass::Zero) {
                if constexpr (reader_zero_num < share_den) {
                    if (!g6_triu::reader_owns<reader_zero_num, share_den>(zero_idx++)) {
                        noc_async_write_tile(cursor.t, output_accessor, zero_page_addr);
                    }
                }
            } else {
                any_nonzero = true;
            }
            g6_triu::advance<tensor_w_tiles, tensor_h_tiles, tile_stride>(cursor);
        }

        // store_nonzero_tiles_block
        cb_wait_front(cb_input_tiles, block_tiles);
        if constexpr (writes_nz) {
            if (any_nonzero) {
                const uint32_t block_addr = get_read_ptr(cb_input_tiles);
                g6_triu::Walk c = block_start;
                for (uint32_t s = 0; s < n; ++s) {
                    const int32_t delta = g6_triu::tile_delta<row_split>(c, d, split);
                    const g6_triu::TileClass cls = g6_triu::classify(delta);
                    const uint32_t slot = block_addr + s * page_bytes;
                    if (split_edges && cls == g6_triu::TileClass::Edge) {
                        g6_triu::store_edge_half<Fmt, 1>(slot, delta, zero_page_addr, output_accessor, c.t);
                    } else if (g6_triu::in_nz_share<edge_mask>(cls)) {
                        if (!g6_triu::reader_owns<reader_nz_num, share_den>(nz_idx++)) {
                            if constexpr (edge_mask == g6_triu::EdgeMask::Owner) {
                                if (cls == g6_triu::TileClass::Edge) {
                                    g6_triu::mask_tile<Fmt, row_split>(slot, c, delta, split);
                                }
                            }
                            noc_async_write_tile(c.t, output_accessor, slot);
                        }
                    }
                    g6_triu::advance<tensor_w_tiles, tensor_h_tiles, tile_stride>(c);
                }
                noc_async_writes_flushed();  // slots must be read out before the reader may refill them
            }
        }
        cb_pop_front(cb_input_tiles, block_tiles);
    }
    noc_async_write_barrier();
}
