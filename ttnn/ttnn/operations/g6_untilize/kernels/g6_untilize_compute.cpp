// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Compute of regime `tile_untilize`: one untilize helper call over all of this core's blocks
// (1 tile row x block_tile_cols tiles each). The unpacker turns bfloat8_b into bfloat16 on the way.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_rows = get_compile_time_arg_val(1);
    constexpr uint32_t block_tile_cols = get_compile_time_arg_val(2);
    const uint32_t num_units = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_tiles, cb_rows);
    compute_kernel_lib::untilize<block_tile_cols, cb_tiles, cb_rows>(num_units);
}
