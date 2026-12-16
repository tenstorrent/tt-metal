// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Each feeder receives its super-block count in CB 6 from x_injector_reader.cpp. For each super-block,
// tilize XR chunks of 32 rows by super_block_tiles K tiles into a single row-tile-major buffer for
// x_injector_writer.cpp. The output CB determines the tile format (bfp8 or bf16).
#include <cstdint>
#include "api/compute/tilize.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "flat_options.hpp"

constexpr uint32_t sbt = flat_options::super_block_tiles;  // K tiles per super-block

void kernel_main() {
    constexpr uint32_t rm_cb = get_named_compile_time_arg_val("x_row_major_cb");
    constexpr uint32_t sb_cb = get_named_compile_time_arg_val("x_super_block_cb");
    constexpr uint32_t xr = flat_options::x_row_tiles;
    cb_wait_front(tt::CBIndex::c_6, 1);  // this feeder's super-block count (from x_injector_reader.cpp)
    const uint32_t num_sb = read_tile_value(tt::CBIndex::c_6, 0, 0);
    cb_pop_front(tt::CBIndex::c_6, 1);
    compute_kernel_hw_startup(rm_cb, sb_cb);
    fast_tilize_init(rm_cb, sbt, sb_cb);
    for (uint32_t b = 0; b < num_sb; ++b) {
        {
            cb_reserve_back(sb_cb, xr * sbt);
        }
        for (uint32_t m = 0; m < xr; ++m) {
            {
                cb_wait_front(rm_cb, 32);
            }
            {
                fast_tilize_block(rm_cb, sbt, sb_cb, 0, m * sbt);
            }
            cb_pop_front(rm_cb, 32);
        }
        cb_push_back(sb_cb, xr * sbt);
    }
    fast_tilize_uninit(rm_cb, sb_cb, sbt);
}
