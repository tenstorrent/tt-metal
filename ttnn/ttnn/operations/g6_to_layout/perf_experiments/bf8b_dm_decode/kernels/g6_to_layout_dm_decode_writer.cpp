// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// bfloat8_b TILE -> ROW_MAJOR bfloat16 decoded on a data-movement RISC: dm_decode (no compute kernel).
//
// A core whose live datums are few spends most of its compute path on the TRISC chain (hw_startup +
// untilize_init ~470 cycles before the first pack) and on the reader -> compute -> writer handshakes.
// Here the RISC decodes each live row straight from the bfp8 tiles in L1 (g6_to_layout_bfp8_decode.hpp,
// bit-exact against the host, NaN included) into a small row stage and writes it: no compute kernel,
// no NaN scan, no cb_nan_marks.
//   R4 (sharded): the tiles are the resident shard (its L1 address is common runtime arg 1, the same on
//   every shard core); no reader kernel.
//   R3 (interleaved, sharded == 0): the tile reader lands whole tiles in cb_tile_window per block (the
//   block walk is the reader's); this kernel waits each block, decodes it and pops it.
// part: 0 decodes and writes the whole live row segment; 1 / 2 the first / second contiguous half of
// its face columns (16 datums = 32 B each), so NCRISC (part 1) and BRISC (part 2) split a row and each
// writes its own segment (face boundaries are 32-B, so both segments keep L1 / DRAM NoC alignment).
// Each live row is written as soon as it is decoded; a tile-row stage is reused only after the writes
// that read it have left (noc_async_writes_flushed).
// dst: 0 = bank cursor (row_issue::PageCursor) per tile-row, stepped per row; 1 = TensorAccessor::get_noc_addr
// per row; 2 = one cursor per block (stepped through every live row) and one-packet writes.
// Helper bypass: compute_kernel_lib::untilize (and the reader's NaN marks) are not used on this path at
// all; the decode is plain RISC code. Zones (G6_STAGE_ZONES builds only): the kernel, each block (decode +
// row writes; R3: its tile-window wait inside), and the final write barrier.

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_row_issue.hpp"
#include "g6_to_layout_bfp8_decode.hpp"

using namespace g6_to_layout;
namespace dec = g6_to_layout::bfp8_decode;

FORCE_INLINE void l1_fence() {
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
}

void kernel_main() {
    constexpr uint32_t cb_stage = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr bool sharded = get_compile_time_arg_val(Geometry::next_ct_arg + 1) != 0;
    constexpr uint32_t cb_tile_window = get_compile_time_arg_val(Geometry::next_ct_arg + 2);
    constexpr uint32_t part = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
    constexpr uint32_t impl = get_compile_time_arg_val(Geometry::next_ct_arg + 4);
    constexpr uint32_t dst_mode = get_compile_time_arg_val(Geometry::next_ct_arg + 5);
    constexpr uint32_t stage_depth = get_compile_time_arg_val(Geometry::next_ct_arg + 6);
    constexpr auto output_args = TensorAccessorArgs<Geometry::next_ct_arg + 7>();
    constexpr uint32_t tile_bytes = dec::TILE_BYTES_BFP8;

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const auto output = TensorAccessor(output_args, output_addr);
    const uint8_t noc = noc_index;

    G6_ZONE("g6_dm_decode");
    CoreBlocks<sharded> blocks;
    Block block;
    uint32_t tiles = 0;
    if constexpr (sharded) {
        tiles = get_common_arg_val<uint32_t>(1);
        // The shard was written by the host (or another program), not through this RISC's cache.
        l1_fence();
    }
    const uint32_t stage_base = get_write_ptr(cb_stage);
    uint32_t stage_slot = 0;
    uint32_t tile_rows_done = 0;
    while (blocks.next(block)) {
        const uint32_t block_pages = moved_tile_rows<sharded>(block) * Geometry::block_cols_tiles;
        G6_ZONE("dm_decode_block");
        if constexpr (!sharded) {
            G6_ZONE("dm_wait_tile_window");
            cb_wait_front(cb_tile_window, block_pages);
            tiles = get_read_ptr(cb_tile_window);
            l1_fence();
        }
        const uint32_t segment_offset = block.col * TILE_ROW_BYTES;
        const uint32_t segment_bytes = row_segment_bytes(block);
        // Face columns of the segment (32 B each), and this RISC's contiguous share of them.
        const uint32_t faces = (segment_bytes + 31) / 32;
        uint32_t f_begin = 0, f_end = faces;
        if constexpr (part == 1) {
            f_end = (faces + 1) / 2;
        } else if constexpr (part == 2) {
            f_begin = (faces + 1) / 2;
        }
        const uint32_t my_offset = f_begin * 32;
        const uint32_t my_bytes = (f_end * 32 < segment_bytes ? f_end * 32 : segment_bytes) - my_offset;
        // dst 2: the live rows of consecutive tile-rows are consecutive pages (first_row_page_of(g + 1) =
        // first_row_page_of(g) + live_rows_of(g)), so one cursor per block steps through all of them.
        auto block_cursor = row_issue::cursor_at(output, first_row_page_of(block.tile_row), segment_offset + my_offset);
        for (uint32_t i = 0; i < block.rows; ++i) {
            const uint32_t g = block.tile_row + i;
            const uint32_t live_rows = live_rows_of(g);
            const uint32_t row_tiles = tiles + i * Geometry::block_cols_tiles * tile_bytes;
            if (tile_rows_done >= stage_depth) {
                // The stage slot about to be refilled was read by writes issued stage_depth tile-rows ago.
                noc_async_writes_flushed();
            }
            const uint32_t stage = stage_base + stage_slot * Geometry::stage_tile_row_bytes;
            if (f_begin < f_end) {
                auto cursor = dst_mode == 2
                                  ? block_cursor
                                  : row_issue::cursor_at(output, first_row_page_of(g), segment_offset + my_offset);
                for (uint32_t r = 0; r < live_rows; ++r) {
                    const uint32_t row_stage = stage + r * Geometry::stage_row_bytes;
#ifndef ABL_NO_DECODE
                    for (uint32_t f = f_begin; f < f_end; ++f) {
                        dec::decode_group<impl>(
                            row_tiles + (f >> 1) * tile_bytes, dec::group_of(r, f & 1), row_stage + f * 32);
                    }
#endif
                    // The NoC reads the stage after the plain stores above.
                    l1_fence();
#ifndef ABL_NO_WRITE
                    if constexpr (dst_mode == 0) {
                        noc_async_write(row_stage + my_offset, cursor.noc_addr(noc), my_bytes);
                        cursor.step();
                    } else if constexpr (dst_mode == 2) {
                        if constexpr (Geometry::stage_row_bytes <= NOC_MAX_BURST_SIZE) {
                            noc_async_write_one_packet(row_stage + my_offset, cursor.noc_addr(noc), my_bytes);
                        } else {
                            noc_async_write(row_stage + my_offset, cursor.noc_addr(noc), my_bytes);
                        }
                        cursor.step();
                    } else {
                        noc_async_write(
                            row_stage + my_offset,
                            output.get_noc_addr(first_row_page_of(g) + r, segment_offset + my_offset),
                            my_bytes);
                    }
#endif
                }
                if constexpr (dst_mode == 2) {
                    block_cursor = cursor;
                }
            }
            stage_slot = stage_slot + 1 == stage_depth ? 0 : stage_slot + 1;
            ++tile_rows_done;
        }
        if constexpr (!sharded) {
            // The decode's loads are done: the tiles are free.
            cb_pop_front(cb_tile_window, block_pages);
        } else {
            tiles += block_pages * tile_bytes;
        }
    }
    {
        G6_ZONE("dm_final_write_barrier");
        noc_async_write_barrier();
    }
}
