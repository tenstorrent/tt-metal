// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_triu compute (R4, ROW_MAJOR 2-byte input only: RmMode::Compute).
//
// tilize_block: the reader hands over, per block, block_tiles pages of cb_rm_rows forming one row-major block
// block_tiles tiles wide (32 rows, already masked; zero-class and ragged slots are unread filler the writer never
// uses). The tilize helper turns it into block_tiles tiles of cb_input_tiles, which the writer consumes exactly as
// on the TILE path. Nominal quantum on both CBs (ring-wrap invariant). Both CBs are uint16 on the host: the
// tilizer moves raw 16-bit patterns (a float format would canonicalize NaN / -0.0 / subnormals).

#include <stdint.h>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_rm_rows = get_compile_time_arg_val(0);
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(2);
    constexpr bool wide = get_compile_time_arg_val(3) != 0;  // 32-bit elements: lossless tilize via 32-bit DEST
    const uint32_t core_tiles = get_arg_val<uint32_t>(0);
    const uint32_t num_blocks = (core_tiles + block_tiles - 1) / block_tiles;

    compute_kernel_hw_startup(cb_rm_rows, cb_input_tiles);
    using namespace compute_kernel_lib::tilize_config;
    constexpr Fp32Mode fp32_mode = wide ? Fp32Mode::Lossless : Fp32Mode::Fast;
    compute_kernel_lib::tilize<
        block_tiles,
        cb_rm_rows,
        cb_input_tiles,
        InitUninitMode::InitAndUninit,
        WaitMode::WaitBlock,
        ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure,
        fp32_mode>(num_blocks);
}
