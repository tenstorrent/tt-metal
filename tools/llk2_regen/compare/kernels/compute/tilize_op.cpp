// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 tilize-op kernel for the llk2::tilize tests (pattern "eltwise", 1 input, block = the row's width in
// tiles): each block of in0 is one tile row of row-major data (32 rows of 32 * block datums); it is tilized into
// block tiles of c_16. Its 2.0 twin is tilize_op_llk2.cpp.
// Defines: FAST_TILIZE (fast_tilize_init / fast_tilize_block / fast_tilize_uninit, the bf16 path of 1.0's
// kernel_lib); FAST_SKIP_REMAP (conv3d: llk_math_reconfig_remap(true) by hand, then fast_tilize_init_skip_remap);
// none: tilize_init / tilize_block / tilize_uninit.
// Runtime args: [num_blocks, block]; CBs: in0 = c_0, out = c_16.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);
#if defined(FAST_SKIP_REMAP)
    MATH((llk_math_reconfig_remap(true)));
    fast_tilize_init_skip_remap(cb_in, block, cb_out);
#elif defined(FAST_TILIZE)
    fast_tilize_init(cb_in, block, cb_out);
#else
    tilize_init(cb_in, block, cb_out);
#endif

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        out.reserve_back(block);
#if defined(FAST_TILIZE) || defined(FAST_SKIP_REMAP)
        fast_tilize_block(cb_in, block, cb_out);
#else
        tilize_block(cb_in, block, cb_out);
#endif
        out.push_back(block);
        in0.pop_front(block);
    }

#if defined(FAST_TILIZE) || defined(FAST_SKIP_REMAP)
    fast_tilize_uninit(cb_in, cb_out, block);
#else
    tilize_uninit(cb_in, cb_out);
#endif
}
