// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The hand-back of an in1 tile of the experimental compute API matmul_tilize_in0.h on Quasar: out = in0 x in1 with two
// tile columns, in0 row-major in its DFB and tilized by the unpacker as it loads, in1 tiled (kt x 2 tiles, k-major).
//
// A PASS is a DST section of pass_rows tile-rows by the two columns. Of every K step it runs one product for each
// accumulator, down the tile-rows and across the columns as lead, other, other, lead, ...: product q is of tile-row
// q / 2 and column sweep_col(q). A tile-row's first product releases in1, and the math thread goes on to SrcA's other
// bank, which holds the K step's other in1 tile; its second product releases in0. So a K step's two in1 tiles are
// loaded once, and a product that takes one of them after its bank was released finds the bank handed back by the
// unpack thread (mm_tilize_in0_keep_in1): one hand-back for every tile-row of a pass behind its first.
//
// The unpack thread's loads and hand-backs each wait for a release and stand in the order of the releases: the
// hand-back of the bank that a tile-row's first product released, then the in0 tile of the tile-row two on, and the
// next K step's in1 tiles behind the K step's last hand-back, ahead of the in0 tile that follows it.
//
// block_walk = 0: a product writes the DST address of its accumulator (mm_tilize_in0_math). 1: the accumulators lie in
// DST in the products' order and a product runs into the tile the one before it left the address at
// (mm_tilize_in0_math_next under mm_tilize_in0_block_init).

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
// The output's tile columns: the two in1 tiles that a K step's products take in turn.
constexpr std::uint32_t PASS_COLS = 2;

// The column, of the two from the lead one, of product q of a K step: 0, 1, 1, 0, 0, 1, ... Product q + 1 shares in0
// (the same tile-row) or in1 (the next tile-row, the same column) with product q.
constexpr std::uint32_t sweep_col(std::uint32_t q) { return (q ^ (q >> 1)) & 1; }
}  // namespace

void kernel_main() {
    constexpr std::uint32_t rt = get_arg(args::rt_dim);
    constexpr std::uint32_t kt = get_arg(args::kt_dim);
    constexpr std::uint32_t pass_rows = get_arg(args::pass_rows);
    constexpr std::uint32_t lead = get_arg(args::lead);  // the output column of a K step's first product
    constexpr bool block_walk = get_arg(args::block_walk) != 0;
    static_assert(rt % pass_rows == 0 && pass_rows >= 2 && lead < PASS_COLS, "whole passes of two tile-rows or more");
    constexpr std::uint32_t products = pass_rows * PASS_COLS;
    constexpr std::uint32_t hand_backs = pass_rows - 1;  // of a K step: one for every tile-row behind the first
    constexpr std::uint32_t row_pitch_faces = kt * FACE_ROWS_A_TILE_ROW;

    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer out(dfb::out);
    const std::uint32_t s_in1 = in1.get_consumer_stride_tiles();

    // Matmul maps in0 to SrcB and in1 to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    mm_tilize_in0_init(dfb::in0, dfb::in1, row_pitch_faces);
    if constexpr (block_walk) {
        mm_tilize_in0_block_init();
    }

    unpack_wait_front_stream(dfb::in1, kt * PASS_COLS);  // in1 stays resident: a hand-back unpacks a tile's row again
    const std::uint32_t w0 = mm_tilize_in0_in1_front(dfb::in1);
    // K step k's in1 tile of the sweep's column col.
    const auto in1_tile = [&](std::uint32_t k, std::uint32_t col)
                              __attribute__((always_inline)) { return w0 + (k * PASS_COLS + (col ^ lead)) * s_in1; };

    for (std::uint32_t pass = 0; pass < rt / pass_rows; ++pass) {
        unpack_wait_front_stream(dfb::in0, pass_rows * kt);
        tile_regs_acquire();
        const auto load_in1 = [&](std::uint32_t k) __attribute__((always_inline)) {
            mm_tilize_in0_unpack_in1(dfb::in1, in1_tile(k, 0));
            mm_tilize_in0_unpack_in1(dfb::in1, in1_tile(k, 1));
        };
        // in0 tile m of the stream from K step k's first on: its own pass_rows, then the next K step's.
        const auto load_in0 = [&](std::uint32_t k, std::uint32_t m) __attribute__((always_inline)) {
            const std::uint32_t step = m < pass_rows ? k : k + 1;
            const std::uint32_t row = m < pass_rows ? m : m - pass_rows;
            if (step < kt) {
                mm_tilize_in0_unpack_in0(dfb::in0, mm_tilize_in0_front_row(dfb::in0, row * kt) + step);
            }
        };
        mm_tilize_in0_keep_in1_init();
        load_in1(0);
        load_in0(0, 0);
        load_in0(0, 1);
        for (std::uint32_t k = 0; k < kt; ++k) {
            // Hand-back j is of the tile that tile-row j's first product released: the lead column's, the other's, ...
            for (std::uint32_t j = 0; j < hand_backs; ++j) {
                mm_tilize_in0_keep_in1(dfb::in1, in1_tile(k, sweep_col(j * PASS_COLS)));
                if (j + 2 < pass_rows + 1) {
                    load_in0(k, j + 2);
                }
            }
            if (k + 1 < kt) {
                load_in1(k + 1);
            }
            load_in0(k, pass_rows + 1);
        }
        for (std::uint32_t k = 0; k < kt; ++k) {
            for (std::uint32_t q = 0; q < products; ++q) {
                // A tile-row's first product releases in1, its second in0, the K step's last both.
                const bool last = q + 1 == products;
                const MatmulRelease release = last                 ? MatmulRelease::Both
                                              : q % PASS_COLS != 0 ? MatmulRelease::In0
                                                                   : MatmulRelease::In1;
                if constexpr (block_walk) {
                    mm_tilize_in0_math_next(dfb::in0, dfb::in1, release, last);
                } else {
                    mm_tilize_in0_math(q, release);
                }
            }
        }
        tile_regs_commit();
        out.reserve_back(products);
        tile_regs_wait();
        for (std::uint32_t q = 0; q < products; ++q) {
            // DST tile q: the output tile of the pass's tile-row q / 2 and column sweep_col(q) from the lead one.
            pack_tile<true>(q, dfb::out, (q / PASS_COLS) * PASS_COLS + (sweep_col(q) ^ lead));
        }
        tile_regs_release();
        out.push_back(products);
        in0.pop_front(pass_rows * kt);
    }
    in1.pop_front(kt * PASS_COLS);
}
