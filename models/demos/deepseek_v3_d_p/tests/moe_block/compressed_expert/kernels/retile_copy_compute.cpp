// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Copies each [8, 32] tile through DEST (out == in): checks the retile, and that unpack and pack take [8, 32] tiles.
// The compressed_custom_mm compute replaces it.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t in_8_cb = get_named_compile_time_arg_val("in_8_cb");
    constexpr uint32_t out_8_cb = get_named_compile_time_arg_val("out_8_cb");
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t kDstTiles = 4;

    compute_kernel_hw_startup(in_8_cb, out_8_cb);
    copy_init(in_8_cb);
    for (uint32_t slice = 0; slice < row_tiles * 4; ++slice) {
        cb_wait_front(in_8_cb, k_tiles);
        cb_reserve_back(out_8_cb, k_tiles);
        for (uint32_t t0 = 0; t0 < k_tiles; t0 += kDstTiles) {
            const uint32_t n = k_tiles - t0 < kDstTiles ? k_tiles - t0 : kDstTiles;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                copy_tile(in_8_cb, t0 + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile<true>(i, out_8_cb, t0 + i);
            }
            tile_regs_release();
        }
        cb_push_back(out_8_cb, k_tiles);
        cb_pop_front(in_8_cb, k_tiles);
    }
}
