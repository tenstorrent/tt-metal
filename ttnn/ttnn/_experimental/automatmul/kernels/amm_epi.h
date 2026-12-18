// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul native output epilogue, shared by the compute kernels (GCB4, DESIGN.md 2.74 "Native epilogue"; compute.cpp
// today, mm2d_compute.cpp / mlp_compute.cpp by NAT12):
// - AMM_MATH_ACT (host defines from hw::unary_act_defines): a ttnn unary op automatmul's pack-thread epilogue (amm_act.h)
//   does not implement, by tt-metal's own SFPU defines (unary_op_utils get_defines, id ACTIVATION, idst i_). Call
//   SFPU_OP_INIT_ACTIVATION (AMM_MATH_EPI_INIT()) once after compute_kernel_hw_startup and again after any copy / bcast
//   init that precedes the final tiles, and AMM_MATH_EPI(n) on the math thread over Dst 0 .. n - 1 right before
//   tile_regs_commit of the final tiles (after a fused bias), as minimal_matmul's fused activation. Exclusive with
//   AMM_SFPU_ACT / AMM_SWIGLU / AMM_PACK_RELU. Without AMM_MATH_ACT both macros are empty.
// - amm_epi::untilize_rows<UB, W>(cb_tiled, cb_rm, rows) (tt-metal's untilize_out): rows tile rows of W tiles, row-major
//   in cb_tiled (already packed, epilogue applied), become 32 rows of W x 32 datums each in cb_rm: each tile row's tiles
//   are copied back into Dst UB at a time (UB divides W, UB <= 4: four fp32 Dst tiles at any sync mode) and
//   pack_untilize_dest<UB, W> writes them at column block c; cb_rm is reserved / pushed W tiles' bytes per tile row, so
//   a writer can follow row by row. Waits for and pops all rows x W tiles of cb_tiled. As tt-metal's
//   reblock_and_untilize (bmm_large_block_zm_fused_bias_activation.cpp). Leaves the copy / untilize state configured
//   (pack_untilize_uninit done): call it last.
#pragma once
#include <cstdint>

#ifdef AMM_MATH_ACT
#if defined(AMM_SFPU_ACT) || defined(AMM_SWIGLU) || defined(AMM_PACK_RELU)
#error "AMM_MATH_ACT replaces the pack-thread epilogue"
#endif
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
// the op's init runs right before every application (NAT12, 2026-12-18): a matmul row MOP (mm_fast.h row_mop_init) and
// some SFPU inits (reciprocal, typecast, unary max / min, signbit, the compare-with-zero ops) both program ADDR_MOD_6,
// so an init done before the matmul would leave the SFPU on the MOP's address modifier. A matmul that follows must
// re-run its own init.
#define AMM_MATH_EPI(n)                         \
    do {                                        \
        SFPU_OP_INIT_ACTIVATION                 \
        for (uint32_t i_ = 0; i_ < (n); ++i_) { \
            SFPU_OP_FUNC_ACTIVATION             \
        }                                       \
    } while (0)
#define AMM_MATH_EPI_INIT() SFPU_OP_INIT_ACTIVATION
#else
#define AMM_MATH_EPI(n)
#define AMM_MATH_EPI_INIT()
#endif

#ifdef AMM_UNTILIZE
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"

namespace amm_epi {
template <uint32_t UB, uint32_t W>
inline void untilize_rows(uint32_t cb_tiled, uint32_t cb_rm, uint32_t rows) {
    static_assert(UB >= 1 && UB <= 4 && W % UB == 0, "untilize_rows: UB must divide W and be <= 4");
    reconfig_data_format_srca(cb_tiled);
    pack_reconfig_data_format(cb_rm);
    copy_init(cb_tiled);
    pack_untilize_dest_init<UB, W>(cb_rm);
    cb_wait_front(cb_tiled, rows * W);
    for (uint32_t r = 0; r < rows; ++r) {
        cb_reserve_back(cb_rm, W);
        for (uint32_t c = 0; c < W / UB; ++c) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < UB; ++j) {
                copy_tile(cb_tiled, r * W + c * UB + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<UB, W>(cb_rm, 1, c);
            tile_regs_release();
        }
        cb_push_back(cb_rm, W);
    }
    pack_untilize_uninit(cb_rm);
    cb_pop_front(cb_tiled, rows * W);
}
}  // namespace amm_epi
#endif
