// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 vec-op kernel for the llk2::vec tests (pattern "eltwise", 1 input): each tile of in0 copied into Dest, an
// SFPU function on it, then packed. Its 2.0 twin is vec_op_llk2.cpp.
// Defines (one of): VEC_SQUARE (square_tile), VEC_FILL (fill_tile, the float of s0's bits), VEC_FILL_BITCAST
// (fill_tile_bitcast), VEC_CLAMP (clamp_tile, s0 and s1), VEC_ADD (add_unary_tile), VEC_MUL (mul_unary_tile),
// VEC_RECIP (recip_tile; with VEC_RECIP_FAST its Approximate mode), VEC_RECIP_FIRST_COLUMN (SDPA's
// recip_tile_first_column: llk_math_eltwise_unary_sfpu_init + sfpu_reciprocal_init<APPROX>, then
// calculate_recip_first_column over VectorMode::C, as compute_common.hpp recip_block_inplace); VEC_SILU (silu_tile);
// each after its *_init; VEC_GELU_TANH (gelu_tanh_tile, fast = false). VEC_LEFT_FACES: VectorMode::C (VEC_ADD,
// VEC_MUL, VEC_RECIP, VEC_SILU through silu_tile's own call, and VEC_GELU_TANH through the SFPU_UNARY_CALL that
// gelu_tanh_tile wraps, which fixes VectorMode::RC).
// Named args: s0, s1 (FP32 bit patterns). Runtime args: [num_blocks, block]; CBs: in0 = c_0, out = c_16.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/fill.h"
#ifdef VEC_GELU_TANH
#include "api/compute/eltwise_unary/gelu.h"
#endif
#include "api/compute/eltwise_unary/recip.h"
#ifdef TRISC_MATH
#include "experimental/llk_sfpu/ckernel_sfpu_sdpa.h"
#endif
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

#ifdef VEC_RECIP_FAST
#define VEC_RECIP_MODE ReciprocalApproxMode::Approximate
#else
#define VEC_RECIP_MODE ReciprocalApproxMode::Default
#endif
#define VEC_RECIP_ACC (DST_ACCUM_MODE ? ReciprocalDestAcc::FP32 : ReciprocalDestAcc::BF16)

#ifdef VEC_LEFT_FACES
#define VEC_MODE VectorMode::C
#else
#define VEC_MODE VectorMode::RC
#endif

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block = get_arg_val<uint32_t>(1);
    constexpr uint32_t s0 = get_named_compile_time_arg_val("s0");
    constexpr uint32_t s1 = get_named_compile_time_arg_val("s1");

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
#if defined(VEC_SQUARE)
    square_tile_init();
#elif defined(VEC_FILL) || defined(VEC_FILL_BITCAST)
    fill_tile_init();
#elif defined(VEC_CLAMP)
    clamp_tile_init();
#elif defined(VEC_GELU_TANH)
    gelu_tanh_tile_init();
#elif defined(VEC_RECIP)
    recip_tile_init<VEC_RECIP_ACC, VEC_RECIP_MODE>();
#elif defined(VEC_RECIP_FIRST_COLUMN)
    MATH(SFPU_UNARY_INIT_FN(reciprocal, sfpu::sfpu_reciprocal_init, (APPROX)));
#elif defined(VEC_SILU)
    silu_tile_init();
#else
    binop_with_scalar_tile_init();
#endif

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        out.reserve_back(block);
        tile_regs_acquire();
        for (uint32_t i = 0; i < block; ++i) {
            copy_tile(cb_in, i, i);
#if defined(VEC_SQUARE)
            square_tile(i);
#elif defined(VEC_FILL)
            fill_tile(i, __builtin_bit_cast(float, s0));
#elif defined(VEC_FILL_BITCAST)
            fill_tile_bitcast(i, s0);
#elif defined(VEC_CLAMP)
            clamp_tile(i, s0, s1);
#elif defined(VEC_ADD)
            add_unary_tile(i, s0, VEC_MODE);
#elif defined(VEC_MUL)
            mul_unary_tile(i, s0, VEC_MODE);
#elif defined(VEC_GELU_TANH) && defined(VEC_LEFT_FACES)
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gelu_tanh, (DST_ACCUM_MODE), i, VectorMode::C));
#elif defined(VEC_GELU_TANH)
            gelu_tanh_tile(i);
#elif defined(VEC_RECIP)
            recip_tile<VEC_RECIP_ACC, VEC_RECIP_MODE>(i, VEC_MODE);
#elif defined(VEC_RECIP_FIRST_COLUMN)
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_recip_first_column, (DST_ACCUM_MODE), i, VectorMode::C));
#elif defined(VEC_SILU) && defined(VEC_LEFT_FACES)
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 8), i, VectorMode::C));
#elif defined(VEC_SILU)
            silu_tile(i);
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
