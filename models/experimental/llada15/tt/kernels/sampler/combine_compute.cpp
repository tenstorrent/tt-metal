// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Token id and probability of 32 rows from the statistics (stats.hpp) of every chip's shard of the vocabulary.
//
// Compile-time args: 0 CHIPS, 1 token ids per chip.

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "stats_sfpu.hpp"

void kernel_main() {
    using namespace sampler;
    compute_kernel_hw_startup(CB_SLOTS, CB_MERGED);
    copy_init(CB_SLOTS);
    MATH((SFPU_UNARY_INIT(unused)));
    merge_slots<get_compile_time_arg_val(0), get_compile_time_arg_val(1), /*PROBABILITY=*/true>();
}
