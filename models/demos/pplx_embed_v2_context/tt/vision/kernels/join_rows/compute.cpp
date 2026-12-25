// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// join_rows, compute: F tiles below each other become 32 F rows of 32 values in L1, which read as 32 rows of 32 F values are
// the F joined tiles. CTAs: F. RTAs: units

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t F = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in = 0, cb_rows = 1, cb_out = 16;
    const uint32_t units = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_in, cb_rows);
    compute_kernel_lib::untilize<1, cb_in, cb_rows>(units * F);
    compute_kernel_lib::tilize<F, cb_rows, cb_out>(units);
}
