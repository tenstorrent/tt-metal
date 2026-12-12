// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 transpose_dest kernel for the llk2::transpose_dest tests (pattern "eltwise", 1 input): each block of in0
// copied into Dest (copy_init / copy_tile), every Dest tile transposed in place (transpose_dest_init /
// transpose_dest<is_32bit = fp32 Dest>, as the DiT rmsnorm calls it), then packed. Its 2.0 twin is
// transpose_dest_op_llk2.cpp.
// Defines: NO_TRANSPOSE (copy only: the negative control's 1.0 side).
// Runtime args: [num_blocks, block]; CBs: in0 = c_0, out = c_16.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        out.reserve_back(block);
        tile_regs_acquire();
        copy_init(cb_in);
        for (uint32_t i = 0; i < block; ++i) {
            copy_tile(cb_in, i, i);
        }
#ifndef NO_TRANSPOSE
        transpose_dest_init<DST_ACCUM_MODE>(cb_in);
        for (uint32_t i = 0; i < block; ++i) {
            transpose_dest<DST_ACCUM_MODE>(i);
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < block; ++i) {
            pack_tile<true>(i, cb_out, i);
        }
        tile_regs_release();
        out.push_back(block);
        in0.pop_front(block);
    }
}
