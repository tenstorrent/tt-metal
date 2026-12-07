// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk compute kernel — attached ONLY in regime "tile_shift" for a block-float input
// (bfloat8_b): a piece that starts inside a tile cannot keep the shared-exponent block format,
// so (like ttnn.chunk) it is returned as bfloat16. This kernel converts the staged source-tile
// pairs cb_pair (bfloat8_b) -> cb_pair_cvt (bfloat16) through unpack/pack; bfloat16 holds every
// bfloat8_b value exactly. Every other regime is a pure byte copy with no compute kernel.
//
// The reader pushes pair blocks in the nominal quantum (2 * block_tiles pages), so the tile
// count is num_pair_blocks * 2 * block_tiles (ragged-block filler slots are converted too and
// ignored by the writer).
//
// CT args:  [0] cb_pair [1] cb_pair_cvt
// Per-core RT: [0] num_pair_tiles

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

void kernel_main() {
    constexpr uint32_t cb_pair = get_compile_time_arg_val(0);
    constexpr uint32_t cb_pair_cvt = get_compile_time_arg_val(1);
    const uint32_t num_pair_tiles = get_arg_val<uint32_t>(0);

    DataflowBuffer dfb_pair(cb_pair);
    DataflowBuffer dfb_cvt(cb_pair_cvt);

    compute_kernel_hw_startup(cb_pair, cb_pair_cvt);
    compute_kernel_lib::copy<compute_kernel_lib::input(cb_pair), compute_kernel_lib::output(cb_pair_cvt)>(
        compute_kernel_lib::IterationShape::tiles(num_pair_tiles), dfb_pair, dfb_cvt);
}
