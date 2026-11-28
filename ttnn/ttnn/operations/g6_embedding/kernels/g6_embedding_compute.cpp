// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding compute: tilize_block for every unit of the core in one helper call
// (tilize init/uninit once per kernel). Both CBs are UInt16, so the bf16 bit patterns
// pass through the unpacker/packer without any float conversion (bit-exact).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_gathered_rows = get_compile_time_arg_val(0);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(2);

    const uint32_t num_units = get_arg_val<uint32_t>(0);

    DeviceZoneScopedN("tilize_block");
    compute_kernel_hw_startup(cb_gathered_rows, cb_output_tiles);
    compute_kernel_lib::tilize<block_width_tiles, cb_gathered_rows, cb_output_tiles>(num_units);
}
