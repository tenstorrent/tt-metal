// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// tail_static compute: tilize the main units (main_w wide) and the tail pieces (tail_w wide), in the
// order the reader produces them. UInt16 CBs: bit-exact. Each tilize call does its own init/uninit
// (the widths differ, so the init of one does not serve the other).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_gathered_rows = get_compile_time_arg_val(0);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t main_w = get_compile_time_arg_val(2);
    constexpr uint32_t tail_w = get_compile_time_arg_val(3);

    const uint32_t main_n = get_arg_val<uint32_t>(0);
    const uint32_t tail_n = get_arg_val<uint32_t>(1);
    const uint32_t tail_first = get_arg_val<uint32_t>(2);

    compute_kernel_hw_startup(cb_gathered_rows, cb_output_tiles);
    if (tail_first && tail_n > 0) {
        compute_kernel_lib::tilize<tail_w, cb_gathered_rows, cb_output_tiles>(tail_n);
    }
    if (main_n > 0) {
        compute_kernel_lib::tilize<main_w, cb_gathered_rows, cb_output_tiles>(main_n);
    }
    if (!tail_first && tail_n > 0) {
        compute_kernel_lib::tilize<tail_w, cb_gathered_rows, cb_output_tiles>(tail_n);
    }
}
