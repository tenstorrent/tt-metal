// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 exp kernel for the llk2::vec_exp tests (pattern "eltwise", 1 input): each tile of in0 copied into Dest, an
// exp on it, then packed. Its 2.0 twin is vec_exp_llk2.cpp. One of:
//   EXP_EXACT        exp_tile_init<false, 1.0, ClampToNegative>; exp_tile<false, EXP_SCALE_EN, ClampToNegative,
//                    EXP_ITER>(i, EXP_VMODE, s >> 16) on math (SDPA: 32 iterations, VectorMode::None; softmax: 8, RC;
//                    8, C for the left faces)
//   EXP_FAST         exp_tile_init<true, s, None>; exp_tile<true, false, None, 32>(i, VectorMode::None) on math
//   EXP_FAST_PACK    the same on the pack thread: exp_packthread_tile_init / exp_packthread_tile after tile_regs_wait,
//                    then STALLWAIT(PACK, SFPU) (ring SDPA's sub_exp_block_bcast_cols)
//   EXP_FIRST_COLUMN SDPA's exp_tile_first_column<false, s >> 16> (calculate_exponential_first_column, VectorMode::C)
//                    after exp_tile_init<false>; EXP_ON_PACK runs both on the pack thread
// Named args: s (FP32 bits, the scale). Defines EXP_ITER, EXP_VMODE (a VectorMode value), EXP_SCALE_EN (0/1).
// Runtime args: [num_blocks, block]; CBs: in0 = c_0, out = c_16.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "experimental/llk_sfpu/ckernel_sfpu_sdpa.h"
#endif

#ifndef EXP_ITER
#define EXP_ITER 32
#endif
#ifndef EXP_VMODE
#define EXP_VMODE 0
#endif
#ifndef EXP_SCALE_EN
#define EXP_SCALE_EN 0
#endif

namespace {

constexpr uint32_t s = get_named_compile_time_arg_val("s");
constexpr uint16_t s_bf16 = s >> 16;

#if defined(EXP_FIRST_COLUMN) && (defined(TRISC_MATH) || defined(TRISC_PACK))
// SDPA's exp_tile_first_column (compute_common.hpp), with its call as it is there.
template <bool SDPA_EXP_APPROX_MODE, uint16_t scale_bf16, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
void exp_tile_first_column(uint32_t idst) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_exponential_first_column,
        (SDPA_EXP_APPROX_MODE, scale_bf16, is_fp32_dest_acc_en),
        idst,
        VectorMode::C);
}
#endif

}  // namespace

void kernel_main() {
    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
#if defined(EXP_EXACT)
    exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
#elif defined(EXP_FAST)
    exp_tile_init<true, s, InputClamping::None>();
#elif defined(EXP_FAST_PACK)
    exp_packthread_tile_init<true, s, InputClamping::None>();
#elif defined(EXP_FIRST_COLUMN) && defined(EXP_ON_PACK)
    exp_packthread_tile_init<false>();
#elif defined(EXP_FIRST_COLUMN)
    exp_tile_init<false>();
#endif

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        in0.wait_front(block);
        out.reserve_back(block);
        tile_regs_acquire();
        for (uint32_t i = 0; i < block; ++i) {
            copy_tile(cb_in, i, i);
#if defined(EXP_EXACT)
            exp_tile<false, EXP_SCALE_EN != 0, InputClamping::ClampToNegative, EXP_ITER>(
                i, static_cast<VectorMode>(EXP_VMODE), s_bf16);
#elif defined(EXP_FAST)
            exp_tile<true, false, InputClamping::None, 32>(i, VectorMode::None);
#elif defined(EXP_FIRST_COLUMN) && !defined(EXP_ON_PACK)
            MATH((exp_tile_first_column<false, s_bf16>(i)));
#endif
        }
        tile_regs_commit();
        tile_regs_wait();
#if defined(EXP_FAST_PACK)
        for (uint32_t i = 0; i < block; ++i) {
            exp_packthread_tile<true, false, InputClamping::None, 32>(i, VectorMode::None);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#elif defined(EXP_FIRST_COLUMN) && defined(EXP_ON_PACK)
        for (uint32_t i = 0; i < block; ++i) {
            PACK((exp_tile_first_column<false, s_bf16>(i)));
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#endif
        for (uint32_t i = 0; i < block; ++i) {
            pack_tile<true>(i, cb_out, i);
        }
        tile_regs_release();
        out.push_back(block);
        in0.pop_front(block);
    }
}
