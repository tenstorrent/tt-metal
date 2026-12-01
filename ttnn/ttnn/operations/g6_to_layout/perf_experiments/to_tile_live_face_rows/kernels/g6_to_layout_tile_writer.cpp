// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// to_tile_live_face_rows experiment copy of the R5/R6 tile writer (BRISC / NoC1).
//
// write_mode (compile-time arg next_ct_arg + 1):
//   0  baseline: one whole-tile write per live tile (the op's writer, unchanged).
//   1  live face rows (A): the tilized tile is written only where it holds live rows. A tile-row with
//      L < 32 live rows: L <= 16 -> faces 0 and 1 rows [0, L) (two L*32-byte writes; one 1024-byte write
//      when L == 16); 16 < L < 32 -> faces 0+1 whole (one 1024-byte write) and faces 2/3 rows [0, L-16).
//      The output's tile padding is free (spec), so the rest of the tile is never written.
//   2  direct (B): no tilize compute. The writer waits on cb_row_stage itself, copies each tile's live
//      row halves into tile layout in a scratch block (the unused cb_tile_block memory) with RISC
//      loads/stores, then writes as mode 1. Bypasses compute_kernel_lib::tilize: with L live rows of 32
//      the Tensix tilize moves 32 rows for L, and its pipeline stage (unpack/math/pack + CB handoff) sits
//      between the reader's barrier and the first write; a 64*L-byte RISC copy per tile is shorter.
// Source and destination offsets of every write are equal modulo the tile (both tile-layout), so the
// NoC alignment of source and destination always matches.

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"

using namespace g6_to_layout;

namespace {

template <typename Accessor>
FORCE_INLINE void write_live_faces(
    uint32_t src, const Accessor& output, uint32_t page, uint32_t live, uint32_t tile_bytes) {
    if (live >= TILE_HW) {
        noc_async_write(src, output.get_noc_addr(page), tile_bytes);
        return;
    }
    if (live < FACE_HW) {
        const uint32_t bytes = live * FACE_ROW_BYTES;
        noc_async_write(src, output.get_noc_addr(page), bytes);
        noc_async_write(src + FACE_BYTES, output.get_noc_addr(page, FACE_BYTES), bytes);
        return;
    }
    noc_async_write(src, output.get_noc_addr(page), 2 * FACE_BYTES);
    if (live > FACE_HW) {
        const uint32_t bytes = (live - FACE_HW) * FACE_ROW_BYTES;
        noc_async_write(src + 2 * FACE_BYTES, output.get_noc_addr(page, 2 * FACE_BYTES), bytes);
        noc_async_write(src + 3 * FACE_BYTES, output.get_noc_addr(page, 3 * FACE_BYTES), bytes);
    }
}

// Live rows of one tile (stage tile-row `row0`, tile column j of the block) into tile layout at `dst`.
FORCE_INLINE void build_live_tile(uint32_t row0, uint32_t j, uint32_t live, uint32_t dst) {
    const uint32_t n = live < TILE_HW ? live : TILE_HW;
    const tt_l1_ptr uint32_t* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(row0 + j * TILE_ROW_BYTES);
    constexpr uint32_t row_words = Geometry::stage_row_bytes / 4;
    for (uint32_t r = 0; r < n; ++r) {
        const uint32_t face_row = (r < FACE_HW ? 0 : 2 * FACE_BYTES) + (r & (FACE_HW - 1)) * FACE_ROW_BYTES;
        tt_l1_ptr uint32_t* d0 = reinterpret_cast<tt_l1_ptr uint32_t*>(dst + face_row);
        tt_l1_ptr uint32_t* d1 = reinterpret_cast<tt_l1_ptr uint32_t*>(dst + face_row + FACE_BYTES);
        // Plain (non-volatile) loads, all 16 issued before the stores: the loads pipeline.
        uint32_t v[16];
#pragma GCC unroll 16
        for (uint32_t w = 0; w < 16; ++w) {
            v[w] = s[w];
        }
#pragma GCC unroll 8
        for (uint32_t w = 0; w < 8; ++w) {
            d0[w] = v[w];
            d1[w] = v[8 + w];
        }
        s += row_words;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_tile_block = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
    constexpr uint32_t write_mode = get_compile_time_arg_val(Geometry::next_ct_arg + 1);
    constexpr uint32_t cb_row_stage = get_compile_time_arg_val(Geometry::next_ct_arg + 2);
    constexpr auto output_args = TensorAccessorArgs<Geometry::next_ct_arg + 3>();
    constexpr uint32_t block_tiles = Geometry::block_rows_tiles * Geometry::block_cols_tiles;
    constexpr uint32_t cb_in = write_mode == 2 ? cb_row_stage : cb_tile_block;

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = get_tile_size(cb_tile_block);
    const auto output = TensorAccessor(output_args, output_addr);
    const uint32_t scratch = get_write_ptr(cb_tile_block);

    G6_ZONE("g6_tile_writer");
    CoreBlocks<false> blocks;
    Block block;
    while (blocks.next(block)) {
        {
            G6_ZONE("wait_tile_block");
            cb_wait_front(cb_in, block_tiles);
        }
        {
            G6_ZONE("store_tiles_block");
            uint32_t tile_row_src = get_read_ptr(cb_in);
            if constexpr (write_mode == 2) {
                // The NoC wrote the stage; drop lines of an earlier block at these addresses.
                invalidate_l1_cache();
                asm volatile("" ::: "memory");
                uint32_t dst = scratch;
                for (uint32_t i = 0; i < block.rows; ++i) {
                    const uint32_t live = live_rows_of(block.tile_row + i);
                    const uint32_t row0 = tile_row_src + i * Geometry::stage_tile_row_bytes;
                    for (uint32_t j = 0; j < block.cols; ++j) {
                        build_live_tile(row0, j, live, dst + j * TILE_BYTES);
                    }
                    dst += Geometry::block_cols_tiles * TILE_BYTES;
                }
                // Drain the stores before the NoC reads the scratch (and keep the compiler from sinking them).
                asm volatile("fence" ::: "memory");
                tile_row_src = scratch;
            }
            for (uint32_t i = 0; i < block.rows; ++i) {
                uint32_t page = (block.tile_row + i) * Geometry::tensor_cols_tiles + block.col;
                const uint32_t live = live_rows_of(block.tile_row + i);
                uint32_t src = tile_row_src;
                for (uint32_t j = 0; j < block.cols; ++j) {
                    if constexpr (write_mode == 0) {
                        noc_async_write(src, output.get_noc_addr(page), tile_bytes);
                    } else {
                        write_live_faces(src, output, page, live, tile_bytes);
                    }
                    ++page;
                    src += tile_bytes;
                }
                tile_row_src += Geometry::block_cols_tiles * tile_bytes;
            }
            {
                G6_ZONE_SUM1("tile_block_writes_flushed");
                noc_async_writes_flushed();
            }
        }
        cb_pop_front(cb_in, block_tiles);
    }
    {
        G6_ZONE("final_write_barrier");
        noc_async_write_barrier();
    }
}
