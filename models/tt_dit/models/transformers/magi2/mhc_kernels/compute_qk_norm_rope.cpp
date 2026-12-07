// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a36_kernels.qk_norm_rope, per unit (one 32-row tile row of q or k, D = 128 = 4 tiles), the arithmetic of the ops it
// replaces, in their order:
//   ss  = row_sumsq(x)                         (compute_sumsq.cpp: SFPU square / addcmul over the 4 tiles, then the
//                                               32 columns folded pairwise by dest transposes and row copies)
//   rs  = rsqrt(ss * (1 / D) + eps)            (MultiModalityRMSNorm.exact: scalar multiply with the +eps post
//                                               activation, unary rsqrt in its precise mode)
//   n_c = (x_c * bcast_col(rs)) * w_c          (compute_norm_apply.cpp, fp32 out)
//   o_c = bf16(n_c * cos_c + rot_c * sin_c)    (compute_rope.cpp; rot built by the reader from n)
// Dest (fp32, half sync: 4 tiles).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/copy_dest_rows.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_CS = get_compile_time_arg_val(1);
constexpr uint32_t CB_W = get_compile_time_arg_val(2);
constexpr uint32_t CB_RS = get_compile_time_arg_val(3);
constexpr uint32_t CB_N = get_compile_time_arg_val(4);
constexpr uint32_t CB_NR = get_compile_time_arg_val(5);
constexpr uint32_t CB_ROT = get_compile_time_arg_val(6);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(7);
constexpr uint32_t UT = get_compile_time_arg_val(8);
constexpr uint32_t INV_BITS = get_compile_time_arg_val(9);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(10);
constexpr uint32_t DT = 4;
constexpr uint32_t ONE = 0x3F800000u;
constexpr uint32_t D_ACC = 0, D_X = 1, D_T = 2;
constexpr uint32_t TC_FP32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t TC_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);

FORCE_INLINE void add_scratch() {
    add_binary_tile_init();
    add_binary_tile(D_ACC, D_T, D_ACC);
}

FORCE_INLINE void copy_from(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_OUT);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);
    CircularBuffer cbx(CB_X), cbcs(CB_CS), cbw(CB_W), cbrs(CB_RS), cbn(CB_N), cbnr(CB_NR), cbrot(CB_ROT), cbo(CB_OUT);
    cbw.wait_front(2 * DT);
    for (uint32_t ui = start; ui < start + count; ++ui) {
#if QK_RMAJ
        // a42 "qkrm": idx = r * 2H + (is_k * H + head) (reader_a36_qknr.cpp); only is_k matters here
#ifndef QK_HK
#define QK_HK (UT / QK_RTM)
#endif
        const uint32_t rem = ui % (UT / QK_RTM + QK_HK);  // a73: GQA k (QK_HK k heads)
        const uint32_t u = rem >= UT / QK_RTM ? UT : 0;
#else
        const uint32_t u = ui;
#endif
        const uint32_t w_off = u >= UT ? DT : 0;
        // ---- row sum of squares (compute_sumsq.cpp, WT = 4, BLOCK = 4)
        cbx.wait_front(DT);
        tile_regs_acquire();
#ifndef QK_DIAG
#define QK_DIAG 0  // a42 timing diagnostics (wrong results): 1 no sum of squares / fold, 2 no RoPE math, 4 no norm math
#endif
        if (QK_DIAG & 1) {
            copy_from(CB_X, 0, D_ACC);
        } else
        for (uint32_t b = 0; b < DT; ++b) {
            copy_from(CB_X, b, D_X);
            if (b == 0) {
                mul_binary_tile_init();
                mul_binary_tile(D_X, D_X, D_ACC);
            } else {
                addcmul_tile_init();
                addcmul_tile<DataFormat::Float32>(D_ACC, D_X, D_X, D_ACC, ONE);
            }
        }
        if (!(QK_DIAG & 1)) {
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(D_ACC);
        copy_dest_values_init();
        for (uint32_t band = 0; band < 4; ++band) {
            copy_dest_rows(D_T, band, D_ACC, band + 4);  // rows 16-31 -> 0-15
        }
        add_scratch();
        copy_dest_values_init();
        copy_dest_rows(D_T, 0, D_ACC, 2);  // rows 8-15 -> 0-7
        copy_dest_rows(D_T, 1, D_ACC, 3);
        add_scratch();
        copy_dest_values_init();
        copy_dest_rows(D_T, 0, D_ACC, 1);  // rows 4-7 -> 0-3
        add_scratch();
        copy_dest_values_init();
        copy_dest_row(D_T, 0, D_ACC, 2);  // rows 2-3 -> 0-1
        copy_dest_row(D_T, 1, D_ACC, 3);
        add_scratch();
        copy_dest_values_init();
        copy_dest_row(D_T, 0, D_ACC, 1);  // row 1 -> 0
        add_scratch();
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(D_ACC);
        // ---- rs = rsqrt(ss / D + eps)
        binop_with_scalar_tile_init();
        mul_unary_tile(D_ACC, INV_BITS);
        add_unary_tile(D_ACC, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile<RsqrtMode::Default>(D_ACC);
        }
        tile_regs_commit();
        tile_regs_wait();
        cbrs.reserve_back(1);
        pack_reconfig_data_format(CB_RS);
        pack_tile(D_ACC, CB_RS);
        cbrs.push_back(1);
        tile_regs_release();
        // ---- n_c = (x_c * rs) * w_c, fp32, to CB_N (this kernel) and CB_NR (the reader's rotation)
        cbrs.wait_front(1);
        for (uint32_t c = 0; c < DT; ++c) {
            tile_regs_acquire();
            copy_from(CB_X, c, 0);
            if (!(QK_DIAG & 4)) {
            reconfig_data_format_srca(CB_RS);
            unary_bcast_init<BroadcastType::COL>(CB_RS);
            unary_bcast<BroadcastType::COL>(CB_RS, 0, 1);
            unary_bcast_uninit<BroadcastType::COL>(CB_RS);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            copy_from(CB_W, w_off + c, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            cbn.reserve_back(1);
            cbnr.reserve_back(1);
            pack_reconfig_data_format(CB_N);
            pack_tile(0, CB_N);
            pack_tile(0, CB_NR);
            cbn.push_back(1);
            cbnr.push_back(1);
            tile_regs_release();
        }
        cbrs.pop_front(1);
        cbx.pop_front(DT);
        // ---- o_c = bf16(n_c * cos_c + rot_c * sin_c)
        cbn.wait_front(DT);
        cbrot.wait_front(DT);
        cbcs.wait_front(2 * DT);
        for (uint32_t c = 0; c < DT; ++c) {
            tile_regs_acquire();
            copy_from(CB_N, c, 0);
            if (!(QK_DIAG & 2)) {
            copy_from(CB_CS, c, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            copy_from(CB_ROT, c, 1);
            copy_from(CB_CS, DT + c, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            }
            typecast_tile_init<TC_FP32, TC_BF16>();
            typecast_tile<TC_FP32, TC_BF16>(0);
            tile_regs_commit();
            tile_regs_wait();
            cbo.reserve_back(1);
            pack_reconfig_data_format(CB_OUT);
            pack_tile(0, CB_OUT);
            cbo.push_back(1);
            tile_regs_release();
        }
        cbn.pop_front(DT);
        cbrot.pop_front(DT);
        cbcs.pop_front(2 * DT);
    }
    cbw.pop_front(2 * DT);
}
