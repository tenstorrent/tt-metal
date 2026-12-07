// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_squeeze bfp pack (Refinement 4, TILE column gather of a bfloat8_b / bfloat4_b tensor only):
// the reader decodes the gathered elements into bfloat16 tiles (cb_gathered); this kernel copies each
// tile through DEST and packs it into cb_out_units in the bfp output format, so the shared exponents
// of the new face rows are formed by the packer, as in stock's page-rebuilding path.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_out_units = 0;
    constexpr uint32_t cb_gathered = 2;
    DataflowBuffer gathered(cb_gathered);
    DataflowBuffer out_units(cb_out_units);

    compute_kernel_hw_startup(cb_gathered, cb_out_units);
    compute_kernel_lib::copy<compute_kernel_lib::input(cb_gathered), compute_kernel_lib::output(cb_out_units)>(
        compute_kernel_lib::IterationShape::tiles(num_tiles), gathered, out_units);
}
