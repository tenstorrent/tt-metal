// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// generic_relayout dtype conversion (only when the output dtype differs from the input's): every tile
// the reader pushes goes unpack (input format) -> DEST -> pack (output format), one kernel_lib copy of
// the core's nominal tiles. The reorder itself is the dataflow kernels' (g6_to_layout_generic.hpp):
// a TILE -> ROW_MAJOR call converts before the writer scatters, a ROW_MAJOR -> TILE call after the
// reader assembles its tiles.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "g6_to_layout_generic.hpp"

using namespace g6_generic;

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(next_ct_arg + 0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(next_ct_arg + 1);
    const uint32_t tiles = get_arg_val<uint32_t>(1) * block_tiles;
    if (tiles == 0) {
        return;
    }
    DataflowBuffer dfb_in(cb_in);
    DataflowBuffer dfb_out(cb_out);
    compute_kernel_hw_startup(cb_in, cb_out);
    compute_kernel_lib::copy<compute_kernel_lib::input(cb_in), compute_kernel_lib::output(cb_out)>(
        compute_kernel_lib::IterationShape::tiles(tiles), dfb_in, dfb_out);
}
