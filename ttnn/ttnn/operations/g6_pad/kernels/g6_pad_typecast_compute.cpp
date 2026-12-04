// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_pad typecast compute (Refinement 11: the bfloat8_b <-> bfloat16 casts of the bf8b round trip).
// One CopyTile -> PackTile chain per tile: the unpacker reads the source CB's format and the packer writes the
// destination CB's format, so the copy IS the cast (bfloat8_b -> bfloat16 exact; bfloat16 -> bfloat8_b packer
// shared-exponent quantisation). It streams between the shared g6_pad_reader (nominal block pushes, ragged
// tail included) and g6_pad_writer (nominal block pops), so it processes the nominal tile count.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

void kernel_main() {
    constexpr uint32_t cb_cast_src = get_compile_time_arg_val(0);
    constexpr uint32_t cb_cast_dst = get_compile_time_arg_val(1);
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);  // num_blocks * block_tiles of this core
    if (num_tiles == 0) {
        return;
    }
    DataflowBuffer src(cb_cast_src);
    DataflowBuffer dst(cb_cast_dst);
    compute_kernel_hw_startup(cb_cast_src, cb_cast_dst);
    compute_kernel_lib::copy<compute_kernel_lib::input(cb_cast_src), compute_kernel_lib::output(cb_cast_dst)>(
        compute_kernel_lib::IterationShape::tiles(num_tiles), src, dst);
}
