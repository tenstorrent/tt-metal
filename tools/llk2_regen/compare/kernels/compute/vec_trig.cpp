// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 sin / cos kernel for the llk2::vec_trig tests (pattern "eltwise", 1 input): each tile of in0 copied into
// Dest, sin_tile (or cos_tile) on it (the kernel's Dest mode: the traced template argument), then packed. Its 2.0
// twin is vec_trig_llk2.cpp.
// Defines: VEC_COS: cos_tile_init / cos_tile instead of sin's. VEC_LEFT_FACES: VectorMode::C (sin_tile / cos_tile
// fix VectorMode::RC, so this calls their SFPU function through the same macro with VectorMode::C).
// Runtime args: [num_blocks, block]; CBs: in0 = c_0, out = c_16.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/trigonometry.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

#ifdef VEC_COS
#define TRIG_INIT cos_tile_init
#define TRIG_TILE cos_tile
#define TRIG_SFPU calculate_cosine
#else
#define TRIG_INIT sin_tile_init
#define TRIG_TILE sin_tile
#define TRIG_SFPU calculate_sine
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
    TRIG_INIT();

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        out.reserve_back(block);
        tile_regs_acquire();
        for (uint32_t i = 0; i < block; ++i) {
            copy_tile(cb_in, i, i);
#ifdef VEC_LEFT_FACES
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, TRIG_SFPU, (APPROX, DST_ACCUM_MODE, 8), i, VectorMode::C));
#else
            TRIG_TILE<DST_ACCUM_MODE>(i);
#endif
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
