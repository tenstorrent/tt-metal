// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Compute of regimes `tile_untilize` and `local_shard`: one untilize helper call over all of this core's
// blocks (1 tile row x block_tile_cols tiles each). The unpacker turns bfloat8_b into bfloat16 on the way.
// resident = 1 (local_shard): cb_tiles is backed on the core's own input shard, every tile is already in
// place and nothing pushes it, so the helper runs with WaitMode::NoWait (its documented "data already in
// the buffer" mode); it still pops, which walks the read pointer through the shard.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_rows = get_compile_time_arg_val(1);
    constexpr uint32_t block_tile_cols = get_compile_time_arg_val(2);
    constexpr bool resident = get_compile_time_arg_val(3) != 0;
    const uint32_t num_units = get_arg_val<uint32_t>(0);

    using namespace compute_kernel_lib::untilize_config;
    constexpr WaitMode wait_mode = resident ? WaitMode::NoWait : WaitMode::WaitBlock;
    compute_kernel_hw_startup(cb_tiles, cb_rows);
    compute_kernel_lib::untilize<block_tile_cols, cb_tiles, cb_rows, InitUninitMode::InitAndUninit, wait_mode>(
        num_units);
}
