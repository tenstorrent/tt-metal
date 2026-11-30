// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Flat expert x injector tilizer (an x helper relay's TRISC). Each super-block (MT row tiles x super_block_tiles K
// tiles of one virtual expert) arrives as MT row-major chunks of 32 rows x 32 tiles (x_injector_reader.cpp) and leaves
// as MT x 32 bfp8 tiles, row tile major, for the relay's multicaster (x_injector_writer.cpp). Named CT args:
// x_row_major_cb (the read chunks' CB), x_super_block_cb (the tiles' CB), flat_options (MT = x_row_tiles, an x block's
// row tiles); RT: 0 super-blocks in total
#include <cstdint>
#include "api/compute/tilize.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "flat_options.hpp"

constexpr uint32_t sbt = flat_options::super_block_tiles;  // K tiles per super-block

void kernel_main() {
    if constexpr (flat_options::preload_only) {  // (a preload launch only reads weights: gate_up_x_forwarder /
                                                 // down_weight_reader)
        return;
    }
    constexpr uint32_t rm_cb = get_named_compile_time_arg_val("x_row_major_cb");
    constexpr uint32_t sb_cb = get_named_compile_time_arg_val("x_super_block_cb");
    constexpr uint32_t mt = flat_options::x_row_tiles;
    cb_wait_front(tt::CBIndex::c_6, 1);  // this relay's super-block count (from x_injector_reader.cpp)
    const uint32_t num_sb = read_tile_value(tt::CBIndex::c_6, 0, 0);
    cb_pop_front(tt::CBIndex::c_6, 1);
    compute_kernel_hw_startup(rm_cb, sb_cb);
    fast_tilize_init(rm_cb, sbt, sb_cb);
    for (uint32_t b = 0; b < num_sb; ++b) {
        {
            cb_reserve_back(sb_cb, mt * sbt);
        }
        for (uint32_t m = 0; m < mt; ++m) {
            {
                cb_wait_front(rm_cb, 32);
            }
            {
                fast_tilize_block(rm_cb, sbt, sb_cb, 0, m * sbt);
            }
            cb_pop_front(rm_cb, 32);
        }
        cb_push_back(sb_cb, mt * sbt);
    }
    fast_tilize_uninit(rm_cb, sb_cb, sbt);
}
