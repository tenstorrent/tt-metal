// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// trunc_fast isolated SFPU bench: one core, one tile resident in L1 (sharded), copied into DEST once, then the
// truncation (TRUNC_VARIANT) applied `reps` times in place on the math thread, packed once. The SFPU sequences are
// data-independent in time, so kernel duration at reps = R minus reps = 1, over R - 1, is the per-tile SFPU cost; only
// reps = 1 is value-checked (re-truncating an Int32 result is not meaningful).
// CT arg 0: re-run the element's init before every exec (models the chain's per-block re-init in the trunc_wrap*
// recipes, where two SFPU element types alternate).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/ttnn/operations/aten_typecast/perf_experiments/trunc_fast/kernels/trunc_sfpu.hpp"

#ifndef TRUNC_VARIANT
#define TRUNC_VARIANT TRUNC_V_BASELINE
#endif

void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t reinit = get_compile_time_arg_val(0);
    constexpr uint32_t in_df = get_compile_time_arg_val(1);
    constexpr uint32_t INT32 = static_cast<uint32_t>(DataFormat::Int32);
    const uint32_t reps = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);

    auto elem_init = []() {
#if TRUNC_VARIANT == TRUNC_V_BASELINE
        typecast_tile_init<in_df, INT32>();
#else
        trunc_bench::Trunc<TRUNC_VARIANT>::init();
#endif
    };
    auto elem_exec = []() {
#if TRUNC_VARIANT == TRUNC_V_BASELINE
        typecast_tile<in_df, INT32>(0);
#else
        trunc_bench::Trunc<TRUNC_VARIANT>::exec_impl(0);
#endif
    };

    cb_reserve_back(cb_in, 1);
    cb_push_back(cb_in, 1);  // the sharded input is already resident
    cb_wait_front(cb_in, 1);

    tile_regs_acquire();
    copy_tile(cb_in, 0, 0);
    elem_init();
    for (uint32_t r = 0; r < reps; ++r) {
        if constexpr (reinit) {
            elem_init();
        }
        elem_exec();
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out, 1);
    pack_tile(0, cb_out, 0);
    cb_push_back(cb_out, 1);
    tile_regs_release();
    cb_pop_front(cb_in, 1);
}
