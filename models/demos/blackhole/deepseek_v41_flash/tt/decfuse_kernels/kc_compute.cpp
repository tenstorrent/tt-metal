// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_KEY_CHAIN (tt/fused_key_chain.py). The ttsim bench kernel of case key_chain (variants ok and
// ok_x = KC_EXACT), clang-formatted (the case copy is the same text).
//
// Fused index-key chain, compute (core j = key tile column j of 128), fp32 DST (HiFi4, fp32_dest_acc_en, the indexer
// ckc; UnpackToDestFp32 on the eltwise input CBs):
//   L  k_j = lat_pre @ wk[:, j] (16 tile products, fp32 accumulation), packed bf16 (the linear's bf16 output; the stock
//      typecast to bf16 is then a copy)                                                                   -> CB_X
//   B, C, D, E: the rms_norm over the 128 dims exactly as owner_cmp (x^2, SQ @ O row sums transposed to row form, the
//      4-core exchange through Z', E2 @ Z' = S/128 + eps, rsqrt, transpose, (k * rstd) * gamma)          -> CB_LAT
//   F  RoPE rows: out = kn * iC (+ (kn @ P(j, j)) * iS on j >= 2), fp32, one bf16 rounding               -> CB_OUT
// Elementwise SFPU ops on rows 0..15 only (VectorMode::R) when T <= 16.
// Compile-time args: 0 T, 1 NC;  runtime args: 0 j.   KC_BROKEN_MATH: the rsqrt of the norm is skipped.
// KC_EXACT (variant ok_x, bit-exact with the stock chain by construction): B..E run on the norm core
// (owner_cmp_kernels/nrm16_*.cpp, the stock rms_norm in a 16-bit DST): k goes out through the writer, the normalized
// tile comes back into CB_LAT; F rounds like the stock bf16 ops: a = bf16(kn * iC) with the stock 0 * x = +0 rule,
// out = bf16(addcmul(a, m, iS)) (the stock SFPU expression, then RNE).  L is the stock linear's maths already.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/transpose_dest.h"
#ifdef KC_EXACT
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/typecast.h"
#endif
#ifdef KC_ZONES  // variant zones: per-stage profiler zones (perf build), off otherwise
#include "tools/profiler/kernel_profiler.hpp"
#define OCZ(n) DeviceZoneScopedN(n)
#else
#define OCZ(n)
#endif

#if defined(KC_EXACT) && defined(TRISC_MATH)
namespace ckernel::sfpu {
// The stock bf16 addcmul (ckernel_sfpu_addcmul.h, fp32_dest_acc_en = false) rounds with SFPSTOCHRND nearest, which
// takes ties away from zero; the typecast's RNE differs from it on exact bf16 midpoints.
template <int ITERATIONS>
inline void kc_round_bf16_nearest() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        // through a vFloat: a vFloat16b store is the 16-bit SFPSTORE, wrong for the fp32 DEST
        v = sfpi::convert<sfpi::vFloat16b>(v, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace {
constexpr uint32_t CB_L = 0, CB_W = 1, CB_X = 2, CB_SQ = 3, CB_E = 4, CB_PART = 5, CB_ZP = 6, CB_GAM = 7, CB_LAT = 8,
                   CB_C = 9, CB_S = 10, CB_P = 11, CB_OUT = 16;
constexpr uint32_t T_ROWS = get_compile_time_arg_val(0);
constexpr VectorMode VM = T_ROWS <= 16 ? VectorMode::R : VectorMode::RC;

// the stock binary SFPU ops (eltwise_binary_sfpu.h) with the vector mode above
#define OC_BIN(OP, i0, i1, o)                                                                  \
    MATH((SFPU_BINARY_CALL(                                                                    \
        DST_SYNC_MODE,                                                                         \
        DST_ACCUM_MODE,                                                                        \
        calculate_sfpu_binary,                                                                 \
        (APPROX, ckernel::BinaryOp::OP, 8, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), \
        i0,                                                                                    \
        i1,                                                                                    \
        o,                                                                                     \
        VM)))
#define OC_MUL(i0, i1, o)                                    \
    MATH((SFPU_BINARY_CALL(                                  \
        DST_SYNC_MODE,                                       \
        DST_ACCUM_MODE,                                      \
        calculate_sfpu_binary_mul,                           \
        (APPROX, ckernel::BinaryOp::MUL, 8, DST_ACCUM_MODE), \
        i0,                                                  \
        i1,                                                  \
        o,                                                   \
        VM)))
#ifdef KC_EXACT
// the stock bf16 multiply (fp32_dest_acc_en = false): fp32 product, RNE to bf16, 0 * x = +0; stored in the fp32 DST
#define OC_MUL16(i0, i1, o)                         \
    MATH((SFPU_BINARY_CALL(                         \
        DST_SYNC_MODE,                              \
        DST_ACCUM_MODE,                             \
        calculate_sfpu_binary_mul,                  \
        (APPROX, ckernel::BinaryOp::MUL, 8, false), \
        i0,                                         \
        i1,                                         \
        o,                                          \
        VM)))
constexpr uint32_t ONE_F32 = 0x3F800000u;  // the addcmul value 1.0
ALWI void addcmul_round_bf16(uint32_t dst) {  // the value kept in the fp32 DST
    MATH((SFPU_UNARY_INIT(unused)));          // plain SFPU address modes (the typecast init programs its own fast path)
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, kc_round_bf16_nearest, (8), dst, VM)));
}
#endif

// copy_init() does not reprogram the unpacker formats: every switch of the copy source between fp32-to-DEST and bf16
// CBs (and back from a matmul) needs a srcA reconfig. Each TRISC runs this control flow, so the tracker stays
// consistent per thread.
uint32_t g_srca = CB_L;
ALWI void ld(uint32_t cb, uint32_t idx, uint32_t dst) {
    reconfig_data_format_srca(g_srca, cb);
    g_srca = cb;
    copy_init(cb);
    copy_tile(cb, idx, dst);
}
// matmul maps in0 -> SrcB and in1 -> SrcA; operands are never UnpackToDestFp32 fp32 CBs.
ALWI void mm_setup(uint32_t in0, uint32_t in1, uint32_t transpose) {
    reconfig_data_format(in1, in0);
    g_srca = in1;
    matmul_init(in0, in1, transpose);
}
ALWI void done(uint32_t dst, uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    tile_regs_release();
}
}  // namespace

void kernel_main() {
    const uint32_t j = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(CB_L, CB_X);

    // ---- L: the linear (bf16 out)
    cb_wait_front(CB_L, 16);
    cb_wait_front(CB_W, 16);
    cb_reserve_back(CB_X, 1);
    {
        OCZ("L");
        mm_setup(CB_L, CB_W, 0);
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < 16; ++kt) {
            matmul_tiles(CB_L, CB_W, kt, kt, 0);
        }
        done(0, CB_X);
    }
    cb_push_back(CB_X, 1);
    cb_pop_front(CB_L, 16);
    cb_pop_front(CB_W, 16);

#ifdef KC_EXACT
    // ---- B..E on the norm core; the writer ships CB_X there and pushes the normalized tile j into CB_LAT
#else
    // ---- B: x * x (fp32; exact for bf16 x)
    cb_wait_front(CB_X, 1);
    cb_reserve_back(CB_SQ, 1);
    {
        OCZ("B");
        tile_regs_acquire();
        ld(CB_X, 0, 0);
        square_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_square, (APPROX, DST_ACCUM_MODE), 0, VM));
        done(0, CB_SQ);
    }
    cb_push_back(CB_SQ, 1);

    // ---- C: partial row sums, row form
    cb_wait_front(CB_SQ, 1);
    cb_wait_front(CB_E, 2);
    cb_reserve_back(CB_PART, 1);
    {
        OCZ("C_mm");
        mm_setup(CB_SQ, CB_E, 0);
        tile_regs_acquire();
        matmul_tiles(CB_SQ, CB_E, 0, 0, 0);  // SQ @ O: column 0 = row sums (x^2 as in0, the stock orientation)
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);  // -> row 0 (fp32, lossless)
        done(0, CB_PART);
    }
    cb_push_back(CB_PART, 1);
    cb_pop_front(CB_SQ, 1);

    // ---- D: the NC partials (Z' rows 0..NC-1, row 16 = eps * 128, other rows zero) -> S/128 + eps -> rstd column
    {
        OCZ("D_wait");
        cb_wait_front(CB_ZP, 1);
    }
    cb_wait_front(CB_GAM, 1);
    cb_reserve_back(CB_LAT, 1);
    mm_setup(CB_E, CB_ZP, 0);
    tile_regs_acquire();
    matmul_tiles(CB_E, CB_ZP, 1, 0, 0);
#ifndef KC_BROKEN_MATH
    {
        OCZ("D_rsqrt");
        rsqrt_tile_init();
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, 8, DST_ACCUM_MODE, false), 0, VectorMode::R));
    }
#endif
    {
        OCZ("D_xpose");
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);
    }

    // ---- E: lat = (x * rstd) * gamma
    ld(CB_X, 0, 1);
    ld(CB_GAM, 0, 2);
    {
        OCZ("E_bcast");
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(1, 0);
        sfpu_mul_bcast_row_init();
        sfpu_mul_bcast_row(1, 2);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(CB_LAT);
    pack_tile(1, CB_LAT);
    tile_regs_release();
    cb_push_back(CB_LAT, 1);
    cb_pop_front(CB_GAM, 1);
    cb_pop_front(CB_X, 1);
    cb_pop_front(CB_ZP, 1);
#endif  // KC_EXACT

    // ---- F: RoPE rows
    OCZ("F");
    cb_wait_front(CB_LAT, 1);
    cb_wait_front(CB_C, 1);
    cb_wait_front(CB_S, 1);
    cb_reserve_back(CB_OUT, 1);
    if (j >= 2) {
        cb_wait_front(CB_P, 1);
        mm_setup(CB_LAT, CB_P, 0);
        tile_regs_acquire();
        matmul_tiles(CB_LAT, CB_P, 0, 0, 2);  // lat @ Pf(j, j)
    } else {
        tile_regs_acquire();
    }
    ld(CB_LAT, 0, 0);
    ld(CB_C, 0, 1);
    mul_binary_tile_init();
#ifdef KC_EXACT
    OC_MUL16(0, 1, 0);  // a = bf16(kn * iC)
    if (j >= 2) {
        ld(CB_S, 0, 1);
        addcmul_tile_init();
        addcmul_tile<DataFormat::Float32>(0, 2, 1, 0, ONE_F32);  // a + (1 * m) * iS
        addcmul_round_bf16(0);
    }  // j < 2: the stock m = 0 tile gives a + 0 * iS = a (a is never -0 after the 0 * x rule)
#else
    OC_MUL(0, 1, 0);  // lat * C
    if (j >= 2) {
        ld(CB_S, 0, 1);
        mul_binary_tile_init();
        OC_MUL(2, 1, 2);
        add_binary_tile_init();
        OC_BIN(ADD, 0, 2, 0);
    }
#endif
    done(0, CB_OUT);
    cb_push_back(CB_OUT, 1);
    if (j >= 2) {
        cb_pop_front(CB_P, 1);
    }
    cb_pop_front(CB_C, 1);
    cb_pop_front(CB_S, 1);
    cb_pop_front(CB_LAT, 1);
#ifndef KC_EXACT
    cb_pop_front(CB_E, 2);
#endif
}
