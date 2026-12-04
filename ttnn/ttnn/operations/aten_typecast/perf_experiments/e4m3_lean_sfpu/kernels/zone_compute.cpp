// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// e4m3_lean_sfpu: MATH-thread-isolated SFPU cost of one E4m3V<variant> call over a 32x32 tile (VectorMode::RC,
// 4 faces x 8 rows). One sharded tile is copied into DEST once and packed once, both OUTSIDE the zone; inside the
// zone the element runs `reps` times on the same DEST tile (its result is on the float8 grid, so re-running it is a
// no-op on the values and the SFPU's time is data-independent). TRISC_1 zone time / reps = ns per tile.
//
// CT args: [variant, do_sfpu]   RT args: [reps]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/debug/kernel_profiler.hpp"
#include "../e4m3_variants.hpp"

void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    constexpr int variant = static_cast<int>(get_compile_time_arg_val(0));
    constexpr uint32_t do_sfpu = get_compile_time_arg_val(1);
    const uint32_t reps = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_tile_init(cb_in);
    if constexpr (do_sfpu) {
        e4m3_lean::E4m3V<variant>::init();
    }

    cb_reserve_back(cb_in, 1);
    cb_push_back(cb_in, 1);  // the sharded input is already resident
    cb_wait_front(cb_in, 1);

    tile_regs_acquire();
    copy_tile(cb_in, 0, 0);
    {
        DeviceZoneScopedN("E4M3_SFPU");
        for (uint32_t r = 0; r < reps; ++r) {
            if constexpr (do_sfpu) {
                e4m3_lean::E4m3V<variant>::exec_impl(0);
            }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out, 1);
    pack_tile(0, cb_out, 0);
    cb_push_back(cb_out, 1);
    tile_regs_release();
    cb_pop_front(cb_in, 1);
}
