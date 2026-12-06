// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_OWNER_CMP_EXACT / DSV41_FUSE_KEY_CHAIN_EXACT (tt/fused_norm16.py). The ttsim bench kernel of variant
// ok_x of cases owner_cmp and key_chain, clang-formatted (the case copy is the same text).
//
// Exact rms_norm core of the ok_x variants, compute. Runs with the stock rms_norm compute config (rmsnorm.cpp
// rmsnorm_default_compute_config: HiFi4, math_approx_mode = true, fp32_dest_acc_en = false, so a 16-bit DST; no
// UnpackToDest) and the stock op sequence of layernorm/device/kernels/compute/layernorm.cpp under RMSNORM without a
// pre-add, one tile row of WT tiles on one core as the stock interleaved factory does:
//   x^2 = mul_tiles(x, x) per tile                        (ckl::square)                              -> N_SQ (bf16)
//   sum over tiles 0..WT-1 by reduce_tile<SUM, REDUCE_ROW> into DST 0 with the scaler tile, then * (1/W) on the SFPU
//                                                          (numeric::row_wise_mean, scale_dest)       -> N_E2 (bf16)
//   rsqrt(E2 + eps): add_tiles, rsqrt_tile<Default> (APPROX = math_approx_mode = true here)          -> N_EP (bf16)
//   per tile t: x * rstd (mul_tiles_bcast_cols)                                                     -> N_F (bf16)
//               * gamma (mul_tiles_bcast_rows, gamma tile t)                                         -> N_O (bf16)
// Every rounding of the stock happens here in the same place: the bf16 packs and the 16-bit DST accumulation of the
// reduce (an fp32-DST kernel cannot reproduce the latter). The data formats are all bf16, so the stock's
// reconfig_data_format calls are kept only where they reprogram the unpacker for a new operand pair.
// Compile-time args: 0 WT, 1 fp32 bits of 1/W.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"

namespace {
constexpr uint32_t N_X = 20, N_SC = 21, N_EPS = 22, N_G = 23, N_SQ = 24, N_E2 = 25, N_EP = 26, N_F = 27, N_O = 28;

ALWI void pack_one(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb);
    tile_regs_release();
}
}  // namespace

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t INV_W = get_compile_time_arg_val(1);

    compute_kernel_hw_startup(N_X, N_X, N_SQ);
    cb_wait_front(N_EPS, 1);
    cb_wait_front(N_X, WT);

    // ---- x^2
    reconfig_data_format(N_X, N_X);
    pack_reconfig_data_format(N_SQ);
    mul_init(N_X, N_X, false);
    cb_reserve_back(N_SQ, WT);
    for (uint32_t t = 0; t < WT; ++t) {
        tile_regs_acquire();
        mul_tiles(N_X, N_X, t, t, 0);
        pack_one(N_SQ);
    }
    cb_push_back(N_SQ, WT);

    // ---- E[x^2]: one DST accumulation over the WT tiles in order, scaled by 1/W
    cb_wait_front(N_SC, 1);
    reconfig_data_format(N_SQ, N_SC);
    tile_regs_acquire();
    reconfig_data_format(N_SC, N_SQ);  // REDUCE_ROW SUM: scaler -> SrcA, data -> SrcB
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(N_SQ, N_SC, N_E2);
    cb_wait_front(N_SQ, WT);
    for (uint32_t t = 0; t < WT; ++t) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(N_SQ, N_SC, t, 0, 0);
    }
    cb_pop_front(N_SQ, WT);
    reduce_uninit();
    reconfig_data_format(N_SQ, N_SC);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_W);
    cb_reserve_back(N_E2, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(N_E2);
    pack_tile(0, N_E2);
    tile_regs_release();
    cb_push_back(N_E2, 1);

    // ---- rstd = rsqrt(E[x^2] + eps)
    cb_wait_front(N_E2, 1);
    cb_reserve_back(N_EP, 1);
    reconfig_data_format(N_E2, N_EPS);
    pack_reconfig_data_format(N_EP);
    add_init(N_E2, N_EPS, false);
    tile_regs_acquire();
    add_tiles(N_E2, N_EPS, 0, 0, 0);
    rsqrt_tile_init();
    rsqrt_tile(0);
    pack_one(N_EP);
    cb_push_back(N_EP, 1);
    cb_pop_front(N_E2, 1);

    // ---- per tile: (x * rstd) * gamma
    cb_wait_front(N_EP, 1);
    cb_wait_front(N_G, WT);
    for (uint32_t t = 0; t < WT; ++t) {
        cb_reserve_back(N_F, 1);
        reconfig_data_format(N_X, N_EP);
        pack_reconfig_data_format(N_F);
        mul_bcast_cols_init(N_X, N_EP);
        tile_regs_acquire();
        mul_tiles_bcast_cols(N_X, N_EP, t, 0, 0);
        pack_one(N_F);
        cb_push_back(N_F, 1);

        cb_wait_front(N_F, 1);
        cb_reserve_back(N_O, 1);
        reconfig_data_format(N_F, N_G);
        pack_reconfig_data_format(N_O);
        mul_bcast_rows_init(N_F, N_G);
        tile_regs_acquire();
        mul_tiles_bcast_rows(N_F, N_G, 0, t, 0);
        pack_one(N_O);
        cb_push_back(N_O, 1);
        cb_pop_front(N_F, 1);
    }
    cb_pop_front(N_EP, 1);
    cb_pop_front(N_G, WT);
    cb_pop_front(N_X, WT);
    cb_pop_front(N_SC, 1);
    cb_pop_front(N_EPS, 1);
}
