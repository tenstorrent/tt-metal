// SPDX-License-Identifier: Apache-2.0
// Matmul worker compute (TRISC): out[32, ncols] = in0[32, Kt*32] x W[:, cols], W streamed in blocks of
// block_tiles K-tiles per output column (host orders the slice column-major: for n, for k).
// Compile-time args: cb_in0, cb_w, cb_out, Kt, block_tiles
// Runtime args: ncols
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t Kt = get_compile_time_arg_val(3);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t blocks_per_col = Kt / block_tiles;
    static_assert(blocks_per_col * block_tiles == Kt, "Kt must be a multiple of block_tiles");
    const uint32_t ncols = get_arg_val<uint32_t>(0);
    if (ncols == 0) {
        return;
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_w, cb_out);
    matmul_init(cb_in0, cb_w);

    cb_wait_front(cb_in0, Kt);
    for (uint32_t n = 0; n < ncols; ++n) {
        tile_regs_acquire();
        for (uint32_t b = 0; b < blocks_per_col; ++b) {
            cb_wait_front(cb_w, block_tiles);
#ifndef SMM_SKIP_MATH
            for (uint32_t i = 0; i < block_tiles; ++i) {
                matmul_tiles(cb_in0, cb_w, b * block_tiles + i, i, 0);
            }
#endif
            cb_pop_front(cb_w, block_tiles);
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    cb_pop_front(cb_in0, Kt);
}
