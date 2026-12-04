// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding compute, tail_balance experiment: the unit count is not known at launch.
// Per claim the reader pushes {n} into cb_ctrl_compute; read_tile_value hands n to all three
// TRISCs (mailbox), then n tile-rows are tilized with the same helper as the op. n = 0 ends.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "g6_embedding_zones.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_gathered_rows = get_compile_time_arg_val(0);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t cb_ctrl_compute = get_compile_time_arg_val(3);

    G6_ZONE("tilize_block");
    compute_kernel_hw_startup(cb_gathered_rows, cb_output_tiles);
    while (true) {
        cb_wait_front(cb_ctrl_compute, 1);
        const uint32_t n = read_tile_value(cb_ctrl_compute, 0, 0);
        cb_pop_front(cb_ctrl_compute, 1);
        if (n == 0) {
            break;
        }
        compute_kernel_lib::tilize<block_width_tiles, cb_gathered_rows, cb_output_tiles>(n);
    }
}
