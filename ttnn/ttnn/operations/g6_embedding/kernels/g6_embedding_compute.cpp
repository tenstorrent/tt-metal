// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding compute: tilize_block for every unit of the core in one helper call
// (tilize init/uninit once per kernel). Both CBs are UInt16, so the bf16 bit patterns
// pass through the unpacker/packer without any float conversion (bit-exact).
// Perf 2: a second call tilizes the remainder tail pieces (tail_width_tiles wide), after the whole units,
// in the reader's order.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "g6_embedding_zones.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_gathered_rows = get_compile_time_arg_val(0);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t tail_width_tiles = get_compile_time_arg_val(3);

    const uint32_t num_units = get_arg_val<uint32_t>(0);
    const uint32_t tail_pieces = get_arg_val<uint32_t>(1);

    if (num_units == 0 && tail_pieces == 0) {
        return;  // runtime_rows: a core past the last unit (the tilize helper asserts a non-empty block count)
    }
    compute_kernel_hw_startup(cb_gathered_rows, cb_output_tiles);
    if (num_units > 0) {
        G6_ZONE("tilize_block");
        compute_kernel_lib::tilize<block_width_tiles, cb_gathered_rows, cb_output_tiles>(num_units);
    }
    if (tail_pieces > 0) {
        G6_ZONE("tilize_tail");
        compute_kernel_lib::tilize<tail_width_tiles, cb_gathered_rows, cb_output_tiles>(tail_pieces);
    }
}
