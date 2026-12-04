// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding table untilize, compute: untilize_block for every unit of the core in one helper call
// (init/uninit once per kernel). Both CBs are UInt16, so the bf16 bit patterns pass through unpack/pack
// without any float conversion (bit-exact).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_table_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_table_rows = get_compile_time_arg_val(1);
    constexpr uint32_t chunk_width_tiles = get_compile_time_arg_val(2);

    const uint32_t num_units = get_arg_val<uint32_t>(0);
    if (num_units == 0) {
        return;  // a core past the table's last unit (the row count is a runtime arg)
    }
    compute_kernel_hw_startup(cb_table_tiles, cb_table_rows);
    compute_kernel_lib::untilize<chunk_width_tiles, cb_table_tiles, cb_table_rows>(num_units);
}
