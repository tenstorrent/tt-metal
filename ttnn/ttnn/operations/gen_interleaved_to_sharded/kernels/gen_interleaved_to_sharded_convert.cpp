// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Gather path, compute stage (output_dtype differs from the input's, TILE only): unpack each input
// tile in its own format and pack it in the output's (bfloat16 / float32 / bfloat8_b), one tile per
// DEST round, through the kernel_lib copy helper (it owns CB sync, DEST sync and the format inits).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_input_pages = get_compile_time_arg_val(0);
    constexpr uint32_t cb_converted = get_compile_time_arg_val(1);
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    DataflowBuffer input_buf(cb_input_pages);
    DataflowBuffer output_buf(cb_converted);

    compute_kernel_hw_startup(cb_input_pages, cb_converted);
    ckl::copy<ckl::input(cb_input_pages), ckl::output(cb_converted)>(
        ckl::IterationShape::tiles(num_tiles), input_buf, output_buf);
}
