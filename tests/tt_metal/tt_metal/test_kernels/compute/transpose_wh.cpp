// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/transpose.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t NHtWt = get_arg(args::NHtWt);
    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);

#ifndef SHORT_INIT
    compute_kernel_hw_startup(dfb::in, dfb::out);
#ifdef RECONFIG_SRCA
    reconfig_data_format_srca(dfb::in);
#endif
    transpose_init(dfb::in);
#else
    // SHORT_INIT path: same as unary_op_init_common(dfb::in, dfb::out) used to expand to.
    compute_kernel_hw_startup(dfb::in, dfb::out);
#ifdef RECONFIG_SRCA
    reconfig_data_format_srca(dfb::in);
#endif
    copy_init(dfb::in);
    transpose_init(dfb::in);
#endif

    // transpose a row-major block:
    // - assumes the tiles come in in column major order from reader
    // - uses reader_unary_transpose_wh
    // - transpose_wh each tile (or each block of BLOCK_NTILES tiles through transpose_block)
#ifdef BLOCK_NTILES
    // Windows of BLOCK_START_IDST + BLOCK_NTILES tiles; NHtWt is a multiple of that. In each window the first
    // BLOCK_START_IDST tiles go through transpose_tile at DST tile i, then transpose_block takes the next BLOCK_NTILES
    // tiles from input tile BLOCK_START_IDST (a nonzero input start) to DST tile BLOCK_START_IDST (a nonzero Dest
    // start).
    constexpr uint32_t ntiles = BLOCK_NTILES;
    constexpr uint32_t start_idst = BLOCK_START_IDST;
    constexpr uint32_t window = start_idst + ntiles;
    static_assert(NHtWt % window == 0, "NHtWt must be a multiple of BLOCK_START_IDST + BLOCK_NTILES");
    for (uint32_t n = 0; n < NHtWt; n += window) {
        dfb_in.wait_front(window);
        dfb_out.reserve_back(window);

        tile_regs_acquire();
        for (uint32_t i = 0; i < start_idst; ++i) {
            transpose_tile(dfb::in, i, i);
        }
        transpose_block(dfb::in, start_idst, start_idst, ntiles);
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t i = 0; i < window; ++i) {
            pack_tile(i, dfb::out);
        }
        tile_regs_release();

        dfb_in.pop_front(window);
        dfb_out.push_back(window);
    }
#else
    for (uint32_t n = 0; n < NHtWt; n++) {
        dfb_in.wait_front(1);
        dfb_out.reserve_back(1);

        tile_regs_acquire();
        transpose_tile(dfb::in, 0, 0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, dfb::out);
        tile_regs_release();

        dfb_in.pop_front(1);
        dfb_out.push_back(1);
    }
#endif
}
