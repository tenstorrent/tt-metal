// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The row broadcast of the experimental compute API matmul_tilize_in0.h on Quasar: out = row + in0 x in1. in0 is
// row-major in its DFB and tilized by the unpacker as it loads, in1 is tiled (kt x ct tiles, k-major), as in
// matmul_tilize_in0_quasar.cpp. row holds one tile for every tile column of the output, in reverse order (tile t is
// column ct - 1 - t, so the tile read and the DST tile written have different indices): the first row of a column's
// tile starts every row of the column's accumulators, and the products add onto it.
// A section is two tile-rows. It begins with the broadcast (mm_tilize_in0_bcast_row_begin, one mm_tilize_in0_bcast_row
// a column for the accumulators of both tile-rows, mm_tilize_in0_bcast_row_end) and goes on to the products with no
// init in between: the product and the broadcast are set up once, before the first section.
// With own_loads the kernel makes the broadcast's two halves apart, as a kernel does whose rows lie in a region of L1
// with no dataflow buffer: the math thread's by the forms of mm_tilize_in0_bcast_row_init and mm_tilize_in0_bcast_row
// that name no buffer, the unpack thread's by the LLK-API calls those forms leave out.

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

// Product p of a section's 2 x ct serpentine: row p / ct, the columns forward on row 0 and backward on row 1.
constexpr std::uint32_t snake_col(std::uint32_t p, std::uint32_t ct) {
    return (p / ct) % 2 == 0 ? p % ct : ct - 1 - p % ct;
}
}  // namespace

void kernel_main() {
    constexpr std::uint32_t rt = get_arg(args::rt_dim);
    constexpr std::uint32_t ct = get_arg(args::ct_dim);
    constexpr std::uint32_t kt = get_arg(args::kt_dim);
    constexpr bool own_loads = get_arg(args::own_loads) != 0;
    constexpr std::uint32_t rows = 2;  // tile-rows a section
    static_assert(rt % rows == 0, "whole sections");
    constexpr std::uint32_t blk = rows * ct;
    constexpr std::uint32_t row_pitch_faces = kt * FACE_ROWS_A_TILE_ROW;

    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer row(dfb::row);
    DataflowBuffer out(dfb::out);
    const std::uint32_t s_in1 = in1.get_consumer_stride_tiles();

    // Matmul maps in0 to SrcB and in1 to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    mm_tilize_in0_init(dfb::in0, dfb::in1, row_pitch_faces);
    if constexpr (own_loads) {
        // LLK direct: the compute API gives the rows' buffer its descriptor together with the math thread's set-up.
        UNPACK((llk_unpack_matmul_tilize_in0_bcast_row_init(dfb::row)));
        mm_tilize_in0_bcast_row_init();
    } else {
        mm_tilize_in0_bcast_row_init(dfb::in0, dfb::in1, dfb::row);
    }

    row.wait_front(ct);                           // the rows stay resident for every section
    unpack_wait_front_stream(dfb::in1, kt * ct);  // and so does in1
    const std::uint32_t w0 = mm_tilize_in0_in1_front(dfb::in1);

    for (std::uint32_t s = 0; s < rt / rows; ++s) {
        tile_regs_acquire();
        mm_tilize_in0_bcast_row_begin(dfb::row);
        for (std::uint32_t c = 0; c < ct; ++c) {
            // column c: DST tiles c and ct + c, from the row's tile ct - 1 - c
            if constexpr (own_loads) {
                // LLK direct: the compute API loads a row together with its copies.
                UNPACK((llk_unpack_matmul_tilize_in0_load_bcast_row(dfb::row, ct - 1 - c)));
                mm_tilize_in0_bcast_row(c, ct, rows);
            } else {
                mm_tilize_in0_bcast_row(dfb::row, ct - 1 - c, c, ct, rows);
            }
        }
        mm_tilize_in0_bcast_row_end(dfb::in0);

        unpack_wait_front_stream(dfb::in0, rows * kt);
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
    row.pop_front(ct);
}
