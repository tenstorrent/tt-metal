// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The experimental compute API matmul_tilize_in0.h on Quasar: out = in0 x in1, in0 row-major in its DFB and tilized
// by the unpacker as it loads (tile-row r of in0 is entries [r kt, (r + 1) kt), one tile's bytes each: 32 rows of
// kt * 32 datums), in1 tiled (kt x ct tiles, k-major). in1 is waited for by the unpack stream alone
// (unpack_wait_front_stream, in0 likewise a section at a time), and the packer's ReLU is switched between sections
// with the packer drained (pack_relu_config_drained): on for the odd sections. A section is two tile-rows, a serpentine
// of 2 x ct products, each releasing only what the next one reloads (mm_tilize_in0_unpack_in0 / _in1,
// mm_tilize_in0_math); the second tile-row's position comes from mm_tilize_in0_next_row, which wraps at the ring's end.
// in0 is popped a tile-row (an op of kt entries) at a time, as next_row takes it: a pop past the ring's end puts the
// read cursor back at its base, so an op must divide the ring, which holds 3 tile-rows and not a whole number of
// sections.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/matmul_tilize_in0.h"
#include "api/compute/experimental/pack_relu_drained.h"
#include "api/compute/experimental/unpack_wait_stream.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

namespace {
// One row of 32 datums in L1 is two face rows: the unit of the tilize row pitch.
constexpr std::uint32_t FACE_ROWS_A_TILE_ROW = 2;

// Product p of a section's 2 x ct serpentine: row p / ct, the columns forward on row 0 and backward on row 1.
constexpr std::uint32_t snake_col(std::uint32_t p, std::uint32_t ct) {
    return (p / ct) % 2 == 0 ? p % ct : ct - 1 - p % ct;
}
}  // namespace

void kernel_main() {
    constexpr std::uint32_t rt = get_arg(args::rt_dim);
    constexpr std::uint32_t ct = get_arg(args::ct_dim);
    constexpr std::uint32_t kt = get_arg(args::kt_dim);
    constexpr std::uint32_t rows = 2;  // tile-rows a section
    static_assert(rt % rows == 0, "whole sections");
    constexpr std::uint32_t blk = rows * ct;
    constexpr std::uint32_t row_pitch_faces = kt * FACE_ROWS_A_TILE_ROW;

    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer out(dfb::out);
    const std::uint32_t s_in1 = in1.get_consumer_stride_tiles();

    // Matmul maps in0 to SrcB and in1 to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    mm_tilize_in0_init(dfb::in0, dfb::in1, row_pitch_faces);

    unpack_wait_front_stream(dfb::in1, kt * ct);  // in1 stays resident for every section
    const std::uint32_t w0 = mm_tilize_in0_in1_front(dfb::in1);

    for (std::uint32_t s = 0; s < rt / rows; ++s) {
        unpack_wait_front_stream(dfb::in0, rows * kt);
        tile_regs_acquire();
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
                mm_tilize_in0_math(r * ct + snake_col(p, ct), release);
            }
        }
        tile_regs_commit();
        pack_relu_config_drained(s % 2 == 1 ? ReluConfig::zero() : ReluConfig::none());
        out.reserve_back(blk);
        tile_regs_wait();
        for (std::uint32_t d = 0; d < blk; ++d) {
            pack_tile(d, dfb::out);
        }
        tile_regs_release();
        out.push_back(blk);
        for (std::uint32_t r = 0; r < rows; ++r) {
            in0.pop_front(kt);
        }
    }
    in1.pop_front(kt * ct);
}
