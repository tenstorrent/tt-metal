// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Probe E: pack_tile to a second ring after pack_untilize_uninit (+ pack_init), from the same DEST section.
//
// Per tile-row of W tiles: copy W tiles into DEST [0, W); untilize them into `out_rm` (one entry per tile-row); then
// pack_untilize_uninit(out_rm), pack_init(out_tiled) when WITH_PACK_INIT, and pack_tile the same W tiles into
// `out_tiled`. The next tile-row re-inits pack_untilize_dest for out_rm, so the switch back is exercised too. Without
// WITH_PACK_INIT (the control) the tile pack keeps the untilize MOP and out_rm's buffer descriptor.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t W = get_arg(args::row_width_tiles);
    constexpr uint32_t rows = get_arg(args::tile_rows);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out_rm(dfb::out_rm);
    DataflowBuffer out_tiled(dfb::out_tiled);
    compute_kernel_hw_startup(dfb::in, dfb::out_rm);
    copy_init(dfb::in);

    for (uint32_t r = 0; r < rows; ++r) {
        pack_untilize_dest_init<W, W>(dfb::out_rm);
        tile_regs_acquire();
        in.wait_front(W);
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        for (uint32_t t = 0; t < W; ++t) {
            copy_tile(dfb::in, t, t);
        }
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        tile_regs_commit();
        tile_regs_wait();

        out_rm.reserve_back(1);
        pack_untilize_dest<W, W>(dfb::out_rm, 1 /*block_rt_dim*/, 0 /*block_c_index*/, 0 /*tile_dst_rt_offset*/);
        out_rm.push_back(1);

        pack_untilize_uninit(dfb::out_rm);
#ifdef WITH_PACK_INIT
        pack_init(dfb::out_tiled);
#endif
        out_tiled.reserve_back(W);
        for (uint32_t t = 0; t < W; ++t) {
            pack_tile(t, dfb::out_tiled);
        }
        out_tiled.push_back(W);

        in.pop_front(W);
        tile_regs_release();
    }
}
