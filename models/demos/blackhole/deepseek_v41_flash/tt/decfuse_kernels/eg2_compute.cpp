// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_ENGRAM_GATE (tt/fused_engram_gate.py). The ttsim bench kernel of case engram_gate (variant ok),
// clang-formatted (the case copy is the same text).
//
// Fused Engram gate v2 (compact layout), compute, fp32 DST (HiFi4, fp32_dest_acc_en, UnpackToDestFp32 on the eltwise
// input CBs). Compact tile (rt, d): row r = 4 t' + i = stream i of token 8 rt + t'.
// Phase 1, per rt, per tile column d (K_i(d), V(d), W(d) resident: read once, in the rt = 0 pass):
//   K_c = sum_i Sel_i,rt @ K_i(d), V_c = Rep_rt @ V(d)   (0/1 selection matmuls of bf16 tiles: exact)
//                                                                                          -> CB_KC, CB_VC (kept)
//   x*x, k*k, (x*w)*k on the SFPU in fp32 (the stock binary_ng order)                                   -> CB_P
//   then the row sums of the rt's 3 x DPC products: P @ O_rt (O_rt = ones in column rt; the products are in0 as in the
//   stock matmul with a ones column: P as the transposed in1 kept less of each product, 1.5-2x the stock's rms error),
//   accumulated over d in DST, transposed in DST (fp32) to row rt, split into hi = bf16(p)
//   and lo = p - hi (both exact through the root's Tf32 matmul)                                 -> CB_ACC (row rt)
// Root (core 0): a, b, c = sum over the NC cores (hi and lo rows of Z', one matmul chain E_rt @ Z' per kind: row
//   rt = rt's sums,
//   the same fixed order every call), then the stock gate ops: a' = rsqrt(a/D + eps), b' = rsqrt(b/D + eps),
//   rstd = a' * b', dot = c * rstd, gate = sigmoid(sqrt(max(|dot|, 1e-6)) * sign(dot))              -> CB_GROW (row rt)
// Every core: gate tile rt (row 0 = gates of compact tile rt) transposed in DST (column 0 = gate of row r) -> CB_GC;
// phase 2: out = X_c + V_c * gate (SFPU column broadcast, fp32)                                       -> CB_OUT
//
// Compile-time args: 0 T, 1 DPC, 2 NC, 3 fp32 bits of 1/D, 4 of eps, 5 of 1e-6;  runtime args: 0 is_root
// EG_BROKEN_MATH: the sigmoid of the gate is skipped.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/eltwise_unary/typecast.h"
#ifdef EG_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define EGZ(n) DeviceZoneScopedN(n)
#else
#define EGZ(n)
#endif

namespace {
constexpr uint32_t CB_X = 0, CB_K = 1, CB_W = 2, CB_V = 3, CB_SEL = 4, CB_E = 5 /* O_rt then E_rt */, CB_KC = 6,
                   CB_VC = 7, CB_P = 8, CB_ACC = 9, CB_ZP = 10, CB_GROW = 11, CB_G = 13, CB_GC = 14, CB_OUT = 16;

uint32_t g_srca = CB_X;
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
#define EG_MUL_R(i0, i1, o)                                  \
    MATH((SFPU_BINARY_CALL(                                  \
        DST_SYNC_MODE,                                       \
        DST_ACCUM_MODE,                                      \
        calculate_sfpu_binary_mul,                           \
        (APPROX, ckernel::BinaryOp::MUL, 8, DST_ACCUM_MODE), \
        i0,                                                  \
        i1,                                                  \
        o,                                                   \
        VectorMode::R)))
ALWI void pre_rsqrt_r(uint32_t d, uint32_t inv_d, uint32_t eps) {
    binop_with_scalar_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, 8, DST_ACCUM_MODE),
        d,
        VectorMode::R,
        inv_d));
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, ADD_UNARY, 8, DST_ACCUM_MODE),
        d,
        VectorMode::R,
        eps));
    rsqrt_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, 8, DST_ACCUM_MODE, false), d, VectorMode::R));
}
ALWI void pre_rsqrt(uint32_t d, uint32_t inv_d, uint32_t eps) {
    binop_with_scalar_tile_init();
    mul_unary_tile(d, inv_d);
    add_unary_tile(d, eps);
    rsqrt_tile_init();
    rsqrt_tile(d);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t DPC = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t INV_D = get_compile_time_arg_val(3);
    constexpr uint32_t EG_EPS_BITS = get_compile_time_arg_val(4);  // not EPS: llk_math_common_api.h #defines EPS
    constexpr uint32_t FLOOR = get_compile_time_arg_val(5);
    constexpr uint32_t NRT = (T + 7) / 8;
    constexpr uint32_t NB = (2 * NC + 31) / 32;  // Z' blocks: rows = hi of every core, then lo of every core
    const bool is_root = get_arg_val<uint32_t>(0) != 0;

    compute_kernel_hw_startup(CB_X, CB_P);
    cb_wait_front(CB_SEL, 5 * NRT);
    cb_wait_front(CB_E, 2 * NRT);

    // ---- phase 1, per compact tile rt, per column d (K_i, V, W resident from the rt = 0 pass: index d)
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        for (uint32_t dd = 0; dd < DPC; ++dd) {
            const uint32_t xi = rt * DPC + dd;
            cb_wait_front(CB_K, 4 * (dd + 1));
            cb_wait_front(CB_V, dd + 1);
            cb_reserve_back(CB_KC, 1);
            cb_reserve_back(CB_VC, 1);
            {
                EGZ("P1_sel");
                mm_setup(CB_SEL, CB_K, 0);
                tile_regs_acquire();
                for (uint32_t i = 0; i < 4; ++i) {
                    matmul_tiles(CB_SEL, CB_K, rt * 5 + i, dd * 4 + i, 0);  // K_c
                }
                matmul_tiles(CB_SEL, CB_V, rt * 5 + 4, dd, 1);  // V_c (same bf16 operand formats)
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_KC);
                pack_tile(0, CB_KC);
                pack_tile(1, CB_VC);
                tile_regs_release();
            }
            cb_push_back(CB_KC, 1);
            cb_push_back(CB_VC, 1);

            cb_wait_front(CB_X, xi + 1);
            cb_wait_front(CB_W, dd + 1);
            cb_wait_front(CB_KC, 1);
            cb_reserve_back(CB_P, 3);
            {
                EGZ("P1_prod");
                tile_regs_acquire();
                ld(CB_X, xi, 0);
                ld(CB_W, dd, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 1);  // x * w
                ld(CB_KC, 0, 2);
                mul_binary_tile(1, 2, 1);  // (x * w) * k
                square_tile_init();
                square_tile(0);  // x * x
                square_tile(2);  // k * k
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(CB_P);
                pack_tile(0, CB_P);
                pack_tile(2, CB_P);
                pack_tile(1, CB_P);
                tile_regs_release();
            }
            cb_push_back(CB_P, 3);
            cb_pop_front(CB_KC, 1);
        }
        cb_wait_front(CB_P, 3 * DPC);
        cb_reserve_back(CB_ACC, 6);
        for (uint32_t k = 0; k < 3; ++k) {
            EGZ("P1_rowsum");
            mm_setup(CB_P, CB_E, 0);
            tile_regs_acquire();
            for (uint32_t dd = 0; dd < DPC; ++dd) {
                matmul_tiles(CB_P, CB_E, dd * 3 + k, rt, 0);  // P @ O_rt: column rt = row sums (the stock orientation)
            }
            transpose_dest_init<true, true>();
            transpose_dest<true, true>(0);  // -> row rt (fp32, lossless)
            // p = hi + lo, hi = bf16(p) (RNE, fp32 encoding), lo = p - hi exact: both survive the root's Tf32 matmul
            // operands (hi exactly, lo to ~2^-20 of p), so the cross-core sum keeps fp32 accuracy
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
            typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_ACC);
            pack_tile(1, CB_ACC);
            pack_tile(0, CB_ACC);
            tile_regs_release();
        }
        cb_push_back(CB_ACC, 6);
        cb_pop_front(CB_P, 3 * DPC);
    }

    // ---- root: cross-core sums and the gate
    if (is_root) {
        cb_wait_front(CB_ZP, 3 * NRT * NB);
        cb_reserve_back(CB_GROW, 1);
        EGZ("R_gate");
        mm_setup(CB_E, CB_ZP, 0);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 3; ++k) {
            for (uint32_t rt = 0; rt < NRT; ++rt) {
                for (uint32_t b = 0; b < NB; ++b) {
                    matmul_tiles(CB_E, CB_ZP, NRT + rt, (k * NRT + rt) * NB + b, k);  // E_rt @ Z': row rt
                }
            }
        }
        // the stock gate ops, on rows 0..15 only (VectorMode::R): rows 0..NRT-1 carry the sums
        pre_rsqrt_r(0, INV_D, EG_EPS_BITS);
        pre_rsqrt_r(1, INV_D, EG_EPS_BITS);
        mul_binary_tile_init();
        EG_MUL_R(0, 1, 0);  // rstd
        EG_MUL_R(2, 0, 2);  // dot = c * rstd
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(2, 1);
        abs_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_abs, (APPROX), 2, VectorMode::R));
        unary_max_tile_init();
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_max_min, (true, APPROX), 2, VectorMode::R, FLOOR));
        sqrt_tile_init();
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sqrt, (APPROX, 8, DST_ACCUM_MODE, false), 2, VectorMode::R));
        sign_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sign, (APPROX), 1, VectorMode::R, 1));
        mul_binary_tile_init();
        EG_MUL_R(2, 1, 2);
#ifndef EG_BROKEN_MATH
        sigmoid_tile_init();
        sigmoid_tile<VectorMode::R>(2);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_GROW);
        pack_tile(2, CB_GROW);
        tile_regs_release();
        cb_push_back(CB_GROW, 1);
        cb_pop_front(CB_ZP, 3 * NRT * NB);
    }

    // ---- gate columns
    cb_wait_front(CB_G, NRT);
    cb_reserve_back(CB_GC, NRT);
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        tile_regs_acquire();
        ld(CB_G, rt, 0);
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_GC);
        pack_tile(0, CB_GC);
        tile_regs_release();
    }
    cb_push_back(CB_GC, NRT);
    cb_pop_front(CB_G, NRT);

    // ---- phase 2: out = X + V * gate
    cb_wait_front(CB_GC, NRT);
    cb_wait_front(CB_VC, DPC * NRT);
    for (uint32_t rt = 0; rt < NRT; ++rt) {
        for (uint32_t dd = 0; dd < DPC; ++dd) {
            const uint32_t xi = rt * DPC + dd;
            cb_reserve_back(CB_OUT, 1);
            EGZ("P2");
            tile_regs_acquire();
            ld(CB_X, xi, 0);
            ld(CB_VC, xi, 1);
            ld(CB_GC, rt, 2);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(1, 2);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_OUT);
            pack_tile(0, CB_OUT);
            tile_regs_release();
            cb_push_back(CB_OUT, 1);
        }
    }
    cb_pop_front(CB_X, DPC * NRT);
    cb_pop_front(CB_VC, DPC * NRT);
    cb_pop_front(CB_K, 4 * DPC);
    cb_pop_front(CB_V, DPC);
    cb_pop_front(CB_W, DPC);
    cb_pop_front(CB_GC, NRT);
    cb_pop_front(CB_SEL, 5 * NRT);
    cb_pop_front(CB_E, 2 * NRT);
}
