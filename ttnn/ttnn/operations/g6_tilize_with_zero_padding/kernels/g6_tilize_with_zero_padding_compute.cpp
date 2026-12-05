// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tilize_with_zero_padding compute — block op `tilize_block_op`.
// One helper call over every piece this core owns: init/uninit once per kernel, one
// tilize_block per (1 tile row x piece_tiles) piece (piece_tiles = block_width_tiles / sub_blocks,
// Refinement 1 pipeline grain). CBs are UInt16 so the standard
// (A2D datacopy) tilize moves the bf16 bits unchanged; fast_tilize is not selected for UInt16.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_rows_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tiles_out = get_compile_time_arg_val(1);
    constexpr uint32_t piece_tiles = get_compile_time_arg_val(2);

    const uint32_t num_pieces = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_rows_in, cb_tiles_out);
    compute_kernel_lib::tilize<piece_tiles, cb_rows_in, cb_tiles_out>(num_pieces);
}
