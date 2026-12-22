// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The row broadcast by two rows of the experimental compute API matmul_tilize_in0.h on Quasar: out = row + in0 x in1.
// in0 is row-major in its DFB and tilized by the unpacker as it loads, in1 is tiled (kt x ct tiles, k-major), and row
// holds one tile for every tile column of the output, in reverse order (tile t is column ct - 1 - t), as in
// matmul_tilize_in0_bcast_row_quasar.cpp: the first row of a column's tile starts every row of the column's
// accumulators, and the products add onto it.
//
// The accumulators are taken in BLOCKS of block_rows tile-rows by two tile columns, in consecutive DST tiles in the
// order of a K step's products: DST tile q of a block is of its tile-row q / 2 and, of its two columns from its lead
// one, of column column_of(q): lead, other, other, lead, ... A product then runs into the tile the one before it left
// the DST address at (mm_tilize_in0_math_next). A DST section is the block_rows tile-rows of all the columns: ct / 2
// blocks, one behind the other. ONE load puts the rows of a block's two columns into SrcB, the lead column's into its
// row 0 (mm_tilize_in0_bcast_rows; odd blocks lead with their second column, which swaps the load's rows), and the
// math thread copies either row into each DST tile of the block, in the tiles' order (mm_tilize_in0_bcast_rows_tile).
//
// block_at_row is the form of the broadcast and of the blocks:
//   0: a block is the first tiles of its section (ct is 2): mm_tilize_in0_bcast_rows_start and _done point the DST
//      address there, under mm_tilize_in0_block_init. A section's last product ends as any other, which leaves the
//      address behind the block: the next section's start takes it back.
//   1: a block starts where mm_tilize_in0_block_at points the DST address, under mm_tilize_in0_block_rel_init:
//      mm_tilize_in0_bcast_rows_wait leaves the address there and mm_tilize_in0_bcast_rows_done_at takes it back for
//      the products.
//
// The copies are set up, and the rows' buffer given its buffer descriptor, in both ways the API has: with block_at_row
// by mm_tilize_in0_bcast_rows_init with the buffers, without it by mm_tilize_in0_bcast_row_init and, behind it, the
// mm_tilize_in0_bcast_rows_init that names no buffer, which puts the two rows' copies in the place of the one-row
// broadcast's.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/matmul_tilize_in0.h"
#include "api/compute/experimental/unpack_wait_stream.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

namespace {
// One row of 32 datums in L1 is two face rows: the unit of the tilize row pitch.
constexpr std::uint32_t FACE_ROWS_A_TILE_ROW = 2;
// The DST rows of a tile: four faces of 16 rows.
constexpr std::uint32_t DST_ROWS_A_TILE = 64;
// A block's tile columns: one load holds a row for each.
constexpr std::uint32_t BLOCK_COLS = 2;

// The column, of a block's two from its lead one, of the accumulator at the block's DST tile q. It is also the row of
// SrcB that the tile starts from.
constexpr std::uint32_t column_of(std::uint32_t q) { return (q ^ (q >> 1)) & 1; }
}  // namespace

void kernel_main() {
    constexpr std::uint32_t rt = get_arg(args::rt_dim);
    constexpr std::uint32_t ct = get_arg(args::ct_dim);
    constexpr std::uint32_t kt = get_arg(args::kt_dim);
    constexpr std::uint32_t block_rows = get_arg(args::block_rows);
    constexpr bool block_at_row = get_arg(args::block_at_row) != 0;
    constexpr std::uint32_t block_tiles = block_rows * BLOCK_COLS;
    constexpr std::uint32_t pairs = ct / BLOCK_COLS;          // the blocks of a section
    constexpr std::uint32_t section_tiles = block_rows * ct;  // the output tiles of a section
    static_assert(rt % block_rows == 0 && ct % BLOCK_COLS == 0, "whole blocks");
    static_assert(
        block_at_row || pairs == 1, "a block that starts at its section's first tile is the section's only one");
    constexpr std::uint32_t row_pitch_faces = kt * FACE_ROWS_A_TILE_ROW;

    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer row(dfb::row);
    DataflowBuffer out(dfb::out);
    const std::uint32_t s_in1 = in1.get_consumer_stride_tiles();

    // Matmul maps in0 to SrcB and in1 to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    mm_tilize_in0_init(dfb::in0, dfb::in1, row_pitch_faces);
    if constexpr (block_at_row) {
        mm_tilize_in0_block_rel_init(block_tiles);
        mm_tilize_in0_bcast_rows_init(dfb::in0, dfb::in1, dfb::row);
    } else {
        mm_tilize_in0_bcast_row_init(dfb::in0, dfb::in1, dfb::row);
        mm_tilize_in0_block_init();
        mm_tilize_in0_bcast_rows_init();
    }

    row.wait_front(ct);                           // the rows stay resident for every section
    unpack_wait_front_stream(dfb::in1, kt * ct);  // and so does in1
    const std::uint32_t w0 = mm_tilize_in0_in1_front(dfb::in1);

    for (std::uint32_t s = 0; s < rt / block_rows; ++s) {
        unpack_wait_front_stream(dfb::in0, block_rows * kt);  // the section's tile-rows of in0, for all its blocks
        tile_regs_acquire();
        std::uint32_t win[block_rows];  // where each tile-row of the section starts in in0
        for (std::uint32_t i = 0; i < block_rows; ++i) {
            win[i] = mm_tilize_in0_front_row(dfb::in0, i * kt);
        }
        for (std::uint32_t j = 0; j < pairs; ++j) {
            const std::uint32_t lead = (s * pairs + j) % 2;  // the block's lead column, of its two
            const std::uint32_t col0 = j * BLOCK_COLS;       // its first tile column of the output
            const std::uint32_t first = j * block_tiles;     // its first DST tile of the section
            const std::uint32_t dest_row = first * DST_ROWS_A_TILE;
            // The rows of the block's two columns in one load, the lead column's first: column c is the buffer's tile
            // ct - 1 - c.
            mm_tilize_in0_bcast_rows(dfb::row, ct - 1 - (col0 + lead), ct - 1 - (col0 + (lead ^ 1)));
            mm_tilize_in0_bcast_row_end();
            if constexpr (block_at_row) {
                mm_tilize_in0_block_at(dest_row);
                mm_tilize_in0_bcast_rows_wait();
            } else {
                mm_tilize_in0_bcast_rows_start();
            }
            for (std::uint32_t q = 0; q < block_tiles; ++q) {
                if (column_of(q) == 0) {
                    mm_tilize_in0_bcast_rows_tile<0>();
                } else {
                    mm_tilize_in0_bcast_rows_tile<1>();
                }
            }
            if constexpr (block_at_row) {
                mm_tilize_in0_bcast_rows_done_at(dest_row);
            } else {
                mm_tilize_in0_bcast_rows_done();
            }
            for (std::uint32_t k = 0; k < kt; ++k) {
                for (std::uint32_t q = 0; q < block_tiles; ++q) {
                    // A tile-row's two products share its in0 tile; the product behind them shares their second in1
                    // tile.
                    const bool new_row = q % BLOCK_COLS == 0;
                    if (q == 0 || !new_row) {
                        mm_tilize_in0_unpack_in1(dfb::in1, w0 + (k * ct + col0 + (column_of(q) ^ lead)) * s_in1);
                    }
                    if (new_row) {
                        mm_tilize_in0_unpack_in0(dfb::in0, win[q / BLOCK_COLS] + k);
                    }
                    // Release what the next product reloads: in1 behind a tile-row's first product, in0 behind its
                    // second, both at the K step's end.
                    const bool last = q + 1 == block_tiles;
                    const MatmulRelease release = last      ? MatmulRelease::Both
                                                  : new_row ? MatmulRelease::In1
                                                            : MatmulRelease::In0;
                    // The K step's last product takes the DST address back to the block's first tile. Where the block
                    // is its section's first tiles, the section's last one does not: the next section's start has to.
                    mm_tilize_in0_math_next(dfb::in0, dfb::in1, release, last && (block_at_row || k + 1 != kt));
                }
            }
        }
        tile_regs_commit();
        out.reserve_back(section_tiles);
        tile_regs_wait();
        for (std::uint32_t j = 0; j < pairs; ++j) {
            const std::uint32_t lead = (s * pairs + j) % 2;
            for (std::uint32_t q = 0; q < block_tiles; ++q) {
                // DST tile q of the block: the output tile of its tile-row q / 2 and its column.
                pack_tile<true>(
                    j * block_tiles + q, dfb::out, (q / BLOCK_COLS) * ct + j * BLOCK_COLS + (column_of(q) ^ lead));
            }
        }
        tile_regs_release();
        out.push_back(section_tiles);
        in0.pop_front(block_rows * kt);
    }
    in1.pop_front(kt * ct);
    row.pop_front(ct);
}
