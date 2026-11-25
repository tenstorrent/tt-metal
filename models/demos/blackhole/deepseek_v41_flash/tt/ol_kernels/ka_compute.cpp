// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// DSV41_KAPPEND key append, compute: per step untilize the 4 cache tiles (cb_cache -> cb_ut), wait for the reader's
// patch (cb_ut2 aliases cb_ut), tilize back (-> cb_out). Same helper calls as the stock update_cache compute kernel.
// CT: 0 cb_cache, 1 cb_ut, 2 cb_ut2, 3 cb_out, 4 steps.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t cb_cache = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ut = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ut2 = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t STEPS = get_compile_time_arg_val(4);
    constexpr uint32_t Wt = 4;
    compute_kernel_hw_startup(cb_cache, cb_ut);
    for (uint32_t i = 0; i < STEPS; ++i) {
        compute_kernel_lib::untilize<Wt, cb_cache, cb_ut>(1);
        compute_kernel_lib::tilize<Wt, cb_ut2, cb_out>(1);
    }
}
