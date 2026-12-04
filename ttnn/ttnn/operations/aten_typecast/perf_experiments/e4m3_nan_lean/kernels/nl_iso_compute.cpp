// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// e4m3_nan_lean isolated SFPU bench: one core, one tile resident in L1 (sharded), copied into DEST once, then the
// E4m3NL element (E4M3_NL_IMPL) applied `reps` times on the math thread (idempotent: e4m3(e4m3(x)) == e4m3(x), and a
// NaN stays NaN), packed once. (t[reps = R] - t[reps = 1]) / (R - 1) is the element's SFPU ns per tile, init hoisted.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/ttnn/operations/aten_typecast/kernels/aten_typecast_lm_elements.hpp"
#include "ttnn/ttnn/operations/aten_typecast/perf_experiments/e4m3_nan_lean/kernels/e4m3_nan_lean.hpp"

void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    const uint32_t reps = get_arg_val<uint32_t>(0);

    using E = aten_typecast::E4m3NL<>;

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    E::init();

    cb_reserve_back(cb_in, 1);
    cb_push_back(cb_in, 1);  // the sharded input is already resident
    cb_wait_front(cb_in, 1);

    tile_regs_acquire();
    copy_tile(cb_in, 0, 0);
    for (uint32_t r = 0; r < reps; ++r) {
        E::exec_impl(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out, 1);
    pack_tile(0, cb_out, 0);
    cb_push_back(cb_out, 1);
    tile_regs_release();
    cb_pop_front(cb_in, 1);
}
