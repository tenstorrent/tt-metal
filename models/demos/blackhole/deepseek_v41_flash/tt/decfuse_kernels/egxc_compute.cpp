// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_ENGRAM_GATE=2, gate and output program, compute (fp32 DST, math_approx_mode off, UnpackToDestFp32 on
// CB_S / CB_X / CB_GB: the stock binary_ng / ternary configuration). Every core computes the gate of all NRT row tiles
// itself from the stock matmul's row sums (column 0 of S), with the calls binary_ng generates for the stock ops, in
// their operand order:
//   rstd = multiply(a, b; both operands: mul_unary 1/D, add_unary eps, rsqrt)
//   dot  = multiply(c, rstd)
//   gate = multiply(dot, dot; lhs: abs, unary_max 1e-6, sqrt; rhs: sign; post: sigmoid)
// then column 0 of the gate tile spread over its row, 0 + bcast(gate) with the SFPU column broadcast (lane mask and
// rotate-adds of zeros: a copy, like the stock ternary reader's fill of the [R, 1] operand)          -> CB_GB
// Then per compact tile (rt, d): V_c = Rep_rt @ V(d) (exact selection, the stock repeat + typecast) and
//   out = addcmul(x, gate, value) with the stock ternary SFPU call (value 1.0)                    -> CB_OUT
//
// Compile-time args: 0 T, 1 DPC, 2 NC, 3 PHASE, 4 fp32 bits of 1/D, 5 of eps, 6 of 1e-6

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/eltwise_unary/fill.h"

namespace {
constexpr uint32_t CB_X = 0, CB_V = 3, CB_SEL = 4, CB_S = 5, CB_VC = 7, CB_GB = 14, CB_OUT = 16;

uint32_t g_srca = CB_S;
ALWI void ld(uint32_t cb, uint32_t idx, uint32_t dst) {
    reconfig_data_format_srca(g_srca, cb);
    g_srca = cb;
    copy_init(cb);
    copy_tile(cb, idx, dst);
}
ALWI void mm_setup(uint32_t in0, uint32_t in1, uint32_t transpose) {
    reconfig_data_format(in1, in0);
    g_srca = in1;
    matmul_init(in0, in1, transpose);
}
ALWI void pre_rsqrt(uint32_t d, uint32_t inv_d, uint32_t eps) {
    binop_with_scalar_tile_init();
    mul_unary_tile(d, inv_d);
    binop_with_scalar_tile_init();
    add_unary_tile(d, eps);
    rsqrt_tile_init();
    rsqrt_tile(d);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t DPC = get_compile_time_arg_val(1);
    constexpr uint32_t INV_D = get_compile_time_arg_val(4);
    constexpr uint32_t EG_EPS_BITS = get_compile_time_arg_val(5);  // not EPS: llk_math_common_api.h #defines EPS
    constexpr uint32_t FLOOR = get_compile_time_arg_val(6);
    constexpr uint32_t NRT = (T + 7) / 8;
    constexpr uint32_t ONE = 0x3F800000;  // addcmul's value

    compute_kernel_hw_startup(CB_S, CB_GB);
    // ---- the gate of every row tile
    cb_wait_front(CB_S, 3 * NRT);
    cb_reserve_back(CB_GB, NRT);
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        tile_regs_acquire();
        ld(CB_S, rt, 0);            // a
        ld(CB_S, NRT + rt, 1);      // b
        ld(CB_S, 2 * NRT + rt, 2);  // c
        pre_rsqrt(0, INV_D, EG_EPS_BITS);
        pre_rsqrt(1, INV_D, EG_EPS_BITS);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);  // rstd
        mul_binary_tile_init();
        mul_binary_tile(2, 0, 2);  // dot = c * rstd
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(2, 1);
        abs_tile_init();
        abs_tile(2);
        unary_max_tile_init();
        unary_max_tile(2, FLOOR);
        sqrt_tile_init();
        sqrt_tile(2);
        sign_tile_init();
        sign_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(2, 1, 2);
        sigmoid_tile_init();
        sigmoid_tile(2);
        fill_tile_init();
        fill_tile(3, 0.0f);
        sfpu_add_bcast_col_init();
        sfpu_add_bcast_col(3, 2);  // gate in (0, 1): 0 + g == g
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_GB);
        pack_tile(3, CB_GB);
        tile_regs_release();
    }
    cb_push_back(CB_GB, NRT);
    cb_pop_front(CB_S, 3 * NRT);

    // ---- out = addcmul(x, gate, value)
    cb_wait_front(CB_SEL, 5 * NRT);
    cb_wait_front(CB_GB, NRT);
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        for (uint32_t dd = 0; dd < DPC; ++dd) {
            cb_wait_front(CB_V, dd + 1);
            cb_reserve_back(CB_VC, 1);
            mm_setup(CB_SEL, CB_V, 0);
            tile_regs_acquire();
            matmul_tiles(CB_SEL, CB_V, rt * 5 + 4, dd, 0);  // V_c
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_VC);
            pack_tile(0, CB_VC);
            tile_regs_release();
            cb_push_back(CB_VC, 1);

            cb_wait_front(CB_X, 1);
            cb_wait_front(CB_VC, 1);
            cb_reserve_back(CB_OUT, 1);
            tile_regs_acquire();
            ld(CB_X, 0, 0);
            ld(CB_GB, rt, 1);
            ld(CB_VC, 0, 2);
            addcmul_tile_init();
            addcmul_tile<DataFormat::Float32>(0, 1, 2, 0, ONE);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_OUT);
            pack_tile(0, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
            cb_pop_front(CB_X, 1);
            cb_pop_front(CB_VC, 1);
        }
    }
    cb_pop_front(CB_V, DPC);
    cb_pop_front(CB_GB, NRT);
    cb_pop_front(CB_SEL, 5 * NRT);
}
