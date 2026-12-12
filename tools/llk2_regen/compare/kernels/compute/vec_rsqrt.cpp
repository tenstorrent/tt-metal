// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 rsqrt kernel for the llk2::vec_rsqrt tests (pattern "eltwise", 1 input): each tile of in0 copied into Dest,
// rsqrt_tile on it (RsqrtMode::Default, the kernel's Dest mode, 8 iterations: the traced template arguments), then
// packed. The approximation comes from the side's math_approx_mode (APPROX), as in the traced norms. Its 2.0 twin is
// vec_rsqrt_llk2.cpp.
// Defines: VEC_LEFT_FACES: VectorMode::C. Runtime args: [num_blocks, block]; CBs: in0 = c_0, out = c_16.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

#ifdef VEC_LEFT_FACES
#define VEC_MODE VectorMode::C
#else
#define VEC_MODE VectorMode::RC
#endif

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    rsqrt_tile_init();

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        out.reserve_back(block);
        tile_regs_acquire();
        for (uint32_t i = 0; i < block; ++i) {
            copy_tile(cb_in, i, i);
            rsqrt_tile<RsqrtMode::Default, DST_ACCUM_MODE, 8>(i, VEC_MODE);
        }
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
