// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A probe for the format of X4's partials on the fabric (tests/test_wire_probe.py), one compute kernel on one core,
// nothing else in the program: [8, 32] tiles of BFloat16 values, as an attention core packs the O tiles of a partial,
// are copied into a buffer of [8, 32] BLOCK-FLOAT tiles (BFP8: a shared exponent per 16 columns of a row, sign + 7
// bits) by the standard copy and pack calls, and from there back into BFloat16 tiles. The three buffers lie over
// host tensors: the host writes the first and reads the other two (the packed block-float tiles as ttnn decodes
// them, and what the unpacker made of them).
//
// It waits on nothing outside its own three threads: the unpack side's only wait is for the tiles its own pack
// thread pushed in the first pass (a fixed count, pushed unconditionally).
//
// Compile-time args: cb_x (BFloat16, host-written), cb_wire (BFP8), cb_out (BFloat16), tiles.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wire = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t tiles = get_compile_time_arg_val(3);

    compute_kernel_hw_startup(cb_x, cb_wire);

    // BFloat16 -> block-float
    copy_init(cb_x);
    cb_reserve_back(cb_wire, tiles);
    for (uint32_t t = 0; t < tiles; ++t) {
        tile_regs_acquire();
        copy_tile(cb_x, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_wire, t);
        tile_regs_release();
    }
    cb_push_back(cb_wire, tiles);

    // block-float -> BFloat16
    reconfig_data_format_srca(cb_x, cb_wire);
    pack_reconfig_data_format(cb_wire, cb_out);
    copy_init(cb_wire);
    cb_wait_front(cb_wire, tiles);
    for (uint32_t t = 0; t < tiles; ++t) {
        tile_regs_acquire();
        copy_tile(cb_wire, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_out, t);
        tile_regs_release();
    }
    cb_pop_front(cb_wire, tiles);
}
