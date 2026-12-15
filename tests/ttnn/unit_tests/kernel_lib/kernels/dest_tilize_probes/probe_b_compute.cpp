// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Probe B: the SrcA tilize route with block_ct_dim < full_ct_dim.
//
// `in` holds one tile-row (32 rows x W tiles, row-major) per entry, default unpack mode (SrcA, then an A2D datacopy
// into DEST); `out` is tiled. One DEST section per tile-row. Inside it the W / B column blocks are tilized in
// reverse order, block k of the loop (column block W/B - 1 - k) landing at DEST [k*B, k*B + B), so the packed order
// shows whether block_c_index really addresses L1 (not just the counter running on). B == W is the control.
//
// TO_DEST (probe A2): the same loop on the to-DEST route, `in` unpacked straight into DEST. Each block is its
// own MOP run under its own loan, so one section holds W / B loans at different dst_base values (a
// tilize_to_dest helper would let several calls fill one section).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "probe_tilize.hpp"

void kernel_main() {
    constexpr uint32_t W = get_arg(args::row_width_tiles);
    constexpr uint32_t B = get_arg(args::block);
    constexpr uint32_t rows = get_arg(args::tile_rows);
    static_assert(W % B == 0);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in, dfb::out);
#ifdef TO_DEST
    UNPACK((probe::unpack_tilize_to_dest_init(dfb::in, W, B)));
#else
    UNPACK((probe::unpack_tilize_srca_init(dfb::in, W, B)));
#endif
    MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
        dfb::in)));

    for (uint32_t r = 0; r < rows; ++r) {
        tile_regs_acquire();
        in.wait_front(1);
        out.reserve_back(W);
        for (uint32_t k = 0; k < W / B; ++k) {
#ifdef TO_DEST
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            UNPACK((probe::unpack_tilize_block_to_dest(dfb::in, W, B, 0 /*tile_row*/, W / B - 1 - k, k * B)));
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
#else
            UNPACK((probe::unpack_tilize_block_srca(dfb::in, W, B, 0 /*tile_row*/, W / B - 1 - k)));
#endif
            MATH((llk_math_eltwise_unary_datacopy_block<
                  DataCopyType::A2D,
                  DST_ACCUM_MODE,
                  BroadcastType::NONE,
                  UnpackToDestEn>(k * B, B, dfb::in)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < W; ++t) {
            pack_tile(t, dfb::out);
        }
        in.pop_front(1);
        out.push_back(W);
        tile_regs_release();
    }
}
