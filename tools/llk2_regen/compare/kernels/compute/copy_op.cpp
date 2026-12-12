// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 copy-op kernel for the llk2::copy tests (pattern "eltwise", 1 input): each tile of in0 into Dest
// (as it is, transposed or broadcast), then packed. Its 2.0 twin is copy_op_llk2.cpp.
// Defines (one of): COPY_TRANSPOSE (transpose_init / transpose_tile), BCAST_ROW, BCAST_COL, BCAST_SCALAR
// (unary_bcast_init / unary_bcast), COPY_BLOCK (copy_init / copy_block, bmm's reload of partials), SEED_WITHIN_FACE
// (SDPA's direct llk_unpack_A_init(0, within-face transpose) + llk_math_eltwise_unary_datacopy_init, then
// copy_tile: the running-max seed of SDPA's reduce_c); none: copy_init / copy_tile.
// PRE_COPY_INIT: copy_init before the op's init (leaves the Src zero flag as a copy does).
// Runtime args: [num_blocks, block]; CBs: in0 = c_0, out = c_16.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/dataflow/dataflow_buffer.h"

#if defined(BCAST_ROW)
#define BCAST_TYPE BroadcastType::ROW
#elif defined(BCAST_COL)
#define BCAST_TYPE BroadcastType::COL
#elif defined(BCAST_SCALAR)
#define BCAST_TYPE BroadcastType::SCALAR
#endif

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);
#ifdef PRE_COPY_INIT
    copy_init(cb_in);
#endif
#if defined(COPY_TRANSPOSE)
    transpose_init(cb_in);
#elif defined(BCAST_TYPE)
    unary_bcast_init<BCAST_TYPE>(cb_in);
#elif defined(SEED_WITHIN_FACE)
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
        0, true /*transpose within 16x16 face*/, cb_in)));
    MATH((llk_math_eltwise_unary_datacopy_init<
          DataCopyType::A2D,
          DST_ACCUM_MODE,
          BroadcastType::NONE,
          false,
          PackMode::Default>(cb_in)));
#else
    copy_init(cb_in);
#endif

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        out.reserve_back(block);
        tile_regs_acquire();
#ifdef COPY_BLOCK
        copy_block(cb_in, 0, 0, block);
#else
        for (uint32_t i = 0; i < block; ++i) {
#if defined(COPY_TRANSPOSE)
            transpose_tile(cb_in, i, i);
#elif defined(BCAST_TYPE)
            unary_bcast<BCAST_TYPE>(cb_in, i, i);
#else
            copy_tile(cb_in, i, i);
#endif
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
