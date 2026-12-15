// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Probe D: pack_untilize_dest into a ring whose entry is one whole tile-row (32 rows x W tiles, row-major),
// on STRIDED rings with C compute threads.
//
// Each NEO takes `rounds` tile-rows (its slice of the rings; the reader deals the W tiles of a row to one NEO).
// Per tile-row: reserve one `out` entry, then for each of the W / B column blocks one DEST section: copy B tiles
// into DEST [0, B), pack_untilize_dest<B, W> at block_c_index cb. Push the entry after the last block.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t W = get_arg(args::row_width_tiles);
    constexpr uint32_t B = get_arg(args::block);
    constexpr uint32_t rounds = get_arg(args::rounds);
    static_assert(W % B == 0);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in, dfb::out);
    copy_init(dfb::in);
    pack_untilize_dest_init<B, W>(dfb::out);

    for (uint32_t r = 0; r < rounds; ++r) {
        out.reserve_back(1);
        for (uint32_t cb = 0; cb < W / B; ++cb) {
            tile_regs_acquire();
            in.wait_front(B);
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            for (uint32_t t = 0; t < B; ++t) {
                copy_tile(dfb::in, t, t);
            }
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<B, W>(dfb::out, 1 /*block_rt_dim*/, cb /*block_c_index*/, 0 /*tile_dst_rt_offset*/);
            in.pop_front(B);
            tile_regs_release();
        }
        out.push_back(1);
    }
    pack_untilize_uninit(dfb::out);
}
