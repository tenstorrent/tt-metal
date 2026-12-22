// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The block calls of the experimental compute API matmul_tilize_in0.h on Quasar: out = in0 x in1 as
// matmul_tilize_in0_quasar.cpp computes it (in0 row-major in its DFB and tilized by the unpacker as it loads, in1
// tiled, kt x ct tiles, k-major; a section two tile-rows of the output), with the products of a section as a BLOCK.
//
// A section's 2 x ct accumulators lie in consecutive DST tiles in the order of the serpentine that the products
// take, from DST tile `first` of the section on. A product then runs into the tile the one before it left the DST
// address at (mm_tilize_in0_math_next), and nothing is written between two products; the pack thread packs DST tile
// first + p into the output tile of product p. How the address comes back to a block's first tile:
//   block_at_row = 0: mm_tilize_in0_block_init. A block is the first tiles of its section (first = 0), and the last
//     product of every K tile closes it, which takes the address back to the section's first tile.
//   block_at_row = 1: mm_tilize_in0_block_rel_init(modifier_tiles), once. mm_tilize_in0_block_at points the address at
//     a section's block, DST tile first_even or first_odd of it. Where a block has modifier_tiles tiles the last
//     product of every K tile closes it, which takes the address back by the block's tiles; where it has not, that
//     product ends as any other and the address is pointed at the block again behind every K tile.
//     With own_sections the kernel also points the address at a section's half of DST itself, the halves in turn, and
//     hands a section over with mm_tilize_in0_block_commit, which leaves the DST section base at the first half
//     (tile_regs_commit moves it from half to half).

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
// The DST tiles of a section: a half of DST.
constexpr std::uint32_t SECTION_TILES = 8;

// Product p of a section's 2 x ct serpentine: row p / ct, the columns forward on row 0 and backward on row 1.
constexpr std::uint32_t snake_col(std::uint32_t p, std::uint32_t ct) {
    return (p / ct) % 2 == 0 ? p % ct : ct - 1 - p % ct;
}
}  // namespace

void kernel_main() {
    constexpr std::uint32_t rt = get_arg(args::rt_dim);
    constexpr std::uint32_t ct = get_arg(args::ct_dim);
    constexpr std::uint32_t kt = get_arg(args::kt_dim);
    constexpr bool block_at_row = get_arg(args::block_at_row) != 0;
    constexpr std::uint32_t first_even = get_arg(args::first_even);
    constexpr std::uint32_t first_odd = get_arg(args::first_odd);
    constexpr std::uint32_t modifier_tiles = get_arg(args::modifier_tiles);
    constexpr bool own_sections = get_arg(args::own_sections) != 0;
    constexpr std::uint32_t rows = 2;  // tile-rows a section
    static_assert(rt % rows == 0, "whole sections");
    constexpr std::uint32_t blk = rows * ct;
    static_assert(
        block_at_row || (first_even == 0 && first_odd == 0), "a block that closes at its section's first tile");
    static_assert(block_at_row || !own_sections, "the kernel points the DST address at a section of its own");
    // Whether the last product of a K tile takes the DST address back to the block's first tile.
    constexpr bool closes = !block_at_row || modifier_tiles == blk;
    constexpr std::uint32_t row_pitch_faces = kt * FACE_ROWS_A_TILE_ROW;

    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer out(dfb::out);
    const std::uint32_t s_in1 = in1.get_consumer_stride_tiles();

    // Matmul maps in0 to SrcB and in1 to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    mm_tilize_in0_init(dfb::in0, dfb::in1, row_pitch_faces);
    if constexpr (block_at_row) {
        mm_tilize_in0_block_rel_init(modifier_tiles);
    } else {
        mm_tilize_in0_block_init();
    }

    unpack_wait_front_stream(dfb::in1, kt * ct);  // in1 stays resident for every section
    const std::uint32_t w0 = mm_tilize_in0_in1_front(dfb::in1);

    for (std::uint32_t s = 0; s < rt / rows; ++s) {
        const std::uint32_t first = s % 2 == 0 ? first_even : first_odd;  // the block's first DST tile of the section
        // Where mm_tilize_in0_block_at finds it: from the DST section base on, which stays at DST's first half where
        // the kernel hands its sections over with mm_tilize_in0_block_commit.
        const std::uint32_t at_row = ((own_sections ? (s % 2) * SECTION_TILES : 0) + first) * DST_ROWS_A_TILE;
        unpack_wait_front_stream(dfb::in0, rows * kt);
        tile_regs_acquire();
        if constexpr (block_at_row) {
            mm_tilize_in0_block_at(at_row);
        }
        const std::uint32_t win0 = mm_tilize_in0_front_row(dfb::in0);
        const std::uint32_t win1 = mm_tilize_in0_next_row(dfb::in0, kt);
        for (std::uint32_t k = 0; k < kt; ++k) {
            for (std::uint32_t p = 0; p < blk; ++p) {
                const std::uint32_t r = p / ct;
                const bool new_row = p % ct == 0;
                if (p == 0 || !new_row) {
                    mm_tilize_in0_unpack_in1(dfb::in1, w0 + (k * ct + snake_col(p, ct)) * s_in1);
                }
                if (new_row) {
                    mm_tilize_in0_unpack_in0(dfb::in0, (r == 0 ? win0 : win1) + k);
                }
                // Release what product p + 1 reloads: in0 when it starts a row, else in1; both at the K step's end.
                const MatmulRelease release = p + 1 == blk        ? MatmulRelease::Both
                                              : (p + 1) % ct == 0 ? MatmulRelease::In0
                                                                  : MatmulRelease::In1;
                mm_tilize_in0_math_next(dfb::in0, dfb::in1, release, closes && p + 1 == blk);
            }
            if constexpr (!closes) {
                mm_tilize_in0_block_at(at_row);
            }
        }
        if constexpr (own_sections) {
            mm_tilize_in0_block_commit();
        } else {
            tile_regs_commit();
        }
        out.reserve_back(blk);
        tile_regs_wait();
        for (std::uint32_t p = 0; p < blk; ++p) {
            pack_tile<true>(first + p, dfb::out, (p / ct) * ct + snake_col(p, ct));
        }
        tile_regs_release();
        out.push_back(blk);
        for (std::uint32_t r = 0; r < rows; ++r) {
            in0.pop_front(kt);
        }
    }
    in1.pop_front(kt * ct);
}
