// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The experimental compute API wait_drained.h on Quasar, in the matmul of matmul_tilize_in0_quasar.cpp: out = in0 x
// in1, in0 row-major in its DFB and tilized by the unpacker as it loads, in1 tiled (kt x ct tiles, k-major), a section
// two tile-rows of the output.
//
// unpack_wait_drained: in0 streams in two layouts, and the unpacker's row pitch is the layout's. A tile-row of the
// first half of the sections is 32 rows of kt * 32 datums, as in that kernel: tile k of it starts k rows one tile wide
// in, and its rows lie kt of them apart. A tile-row of the second half is its kt tiles one after another, each 32 rows
// of 32 datums: tile k starts k * 32 rows in, and its rows follow one another. Between the two halves the unpack thread
// waits until the Tensix has taken every load of the first half and then sets the unpackers up again, with the other
// pitch: mm_tilize_in0_init writes the pitch from the thread, and no load of the first half may start under it.
//
// pack_wait_drained: the packer's ReLU is on for the odd sections. Ahead of a section's packs the pack thread waits
// until the packer has written the section before, and then switches the mode with pack_relu_config, which writes it
// at once: no pack of the section before may run under the new mode.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/matmul_tilize_in0.h"
#include "api/compute/experimental/unpack_wait_stream.h"
#include "api/compute/experimental/wait_drained.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

namespace {
// One row of 32 datums in L1 is two face rows: the unit of the tilize row pitch.
constexpr std::uint32_t FACE_ROWS_A_TILE_ROW = 2;
// The rows of a tile: what one tile-sized entry of in0 holds, in L1 rows one tile wide.
constexpr std::uint32_t TILE_ROWS = 32;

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
    constexpr std::uint32_t sections = rt / rows;
    static_assert(rt % rows == 0 && sections % 2 == 0, "whole sections, as many in either layout of in0");
    constexpr std::uint32_t blk = rows * ct;

    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer out(dfb::out);
    const std::uint32_t s_in1 = in1.get_consumer_stride_tiles();

    // Matmul maps in0 to SrcB and in1 to SrcA. The first half's tile-rows of in0 are kt tiles wide.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    mm_tilize_in0_init(dfb::in0, dfb::in1, kt * FACE_ROWS_A_TILE_ROW);

    unpack_wait_front_stream(dfb::in1, kt * ct);  // in1 stays resident for every section
    const std::uint32_t w0 = mm_tilize_in0_in1_front(dfb::in1);

    for (std::uint32_t s = 0; s < sections; ++s) {
        const bool tile_by_tile = s >= sections / 2;  // the layout of this section's tile-rows of in0
        if (s == sections / 2) {
            // The second half's tile-rows are one tile wide. Every load of the first half is taken before the init
            // gives the unpacker their pitch.
            unpack_wait_drained();
            mm_tilize_in0_init(dfb::in0, dfb::in1, FACE_ROWS_A_TILE_ROW);
        }
        // Tile k of a tile-row starts k times this many rows one tile wide after the tile-row's first entry.
        const std::uint32_t tile_step = tile_by_tile ? TILE_ROWS : 1;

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
                    mm_tilize_in0_unpack_in0(dfb::in0, (r == 0 ? win0 : win1) + k * tile_step);
                }
                // Release what product p + 1 reloads: in0 when it starts a row, else in1; both at the K step's end.
                const MatmulRelease release = p + 1 == blk        ? MatmulRelease::Both
                                              : (p + 1) % ct == 0 ? MatmulRelease::In0
                                                                  : MatmulRelease::In1;
                mm_tilize_in0_math(r * ct + snake_col(p, ct), release);
            }
        }
        tile_regs_commit();
        // The section before is in L1 before the mode changes: its packs keep the mode they were issued under.
        pack_wait_drained();
        pack_relu_config(s % 2 == 1 ? ReluConfig::zero() : ReluConfig::none());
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
