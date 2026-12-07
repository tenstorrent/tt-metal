// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_OWNER_CMP (tt/fused_owner_cmp.py). The ttsim bench kernel of case owner_cmp (variants ok and
// ok_x = OC_EXACT), clang-formatted (the case copy is the same text).
//
// Fused owner-layer compressor tail, 16-core form, compute (core j = latent tile column j), fp32 DST (HiFi4,
// fp32_dest_acc_en, UnpackToDestFp32 on the eltwise input CBs):
//   A  d = a - cs (kv, score halves), pooled = cs_kv + d_kv * sigmoid(d_sc), packed bf16 (the typecast)   -> CB_X
//   B  x * x (fp32)                                                                                       -> CB_SQ
//   C  this core's 32-column partial row sums: SQ @ O (O = ones in column 0; x^2 as in0 like the stock row reduction:
//      as the transposed in1 it kept less of each product), transposed in DST to row form,
//      row 0 = [p_j(0) .. p_j(31)]                                                                        -> CB_PART
//      (the writer copies row 0 into row j of Z' = CB_ZP on all 16 cores; Z' row 16 = eps * 512)
//   D  E2 @ Z': row 0 = S/512 + eps (rows 1..15 = eps, so every rsqrt'ed entry is finite), the same sum order on every
//      core; rsqrt on rows 0..15 (VectorMode::R), transpose in DST (fp32, lossless) so column 0 = rstd(row)
//   E  lat = (x * rstd) * gamma: SFPU column broadcast of rstd, row broadcast of gamma row 0, packed bf16
//                                                                                              -> CB_LAT, CB_PRE
//   F  RoPE rows in fp32, one bf16 rounding: out = lat * C (+ (lat @ Pf(j, j)) * S on j >= 14). The pair swap pairs
//      (2i, 2i+1) never straddle a 32-column tile, so the off-diagonal Pf tile blocks are 0 and every column j < 14 has
//      an exact 0 matmul term (the stock m + 0 * S = m); lat @ Pf(j, j) is a signed permutation of lat (exact).
//      The stock chain rounds lat * C to bf16 before the addcmul; here it stays fp32 (only columns 14, 15 can differ,
//      by <= 1 ulp).
// Elementwise SFPU ops run on faces 0-1 only (rows 0..15, VectorMode::R) when T <= 16: rows >= T are padding.
// Compile-time args: 0 U, 1 n, 2-3 (reader/writer only);  runtime args: 0 j
// OC_BROKEN_MATH: d_kv * d_sc instead of d_kv * sigmoid(d_sc).  OC_XPOSE_MM: the transpose of D as a matmul with an
// identity tile (row packed fp32 and re-read: Tf32) instead of the in-DST transpose.
// OC_EXACT (variant ok_x, bit-exact with the stock chain by construction): A uses the stock fp32 addcmul expression
// ((1 * d_kv) * sig + cs_kv, one SFPU expression) and the stock typecast (SFPU RNE) instead of mul + add + pack; B..E
// run on the norm core (nrm16_*.cpp, the stock rms_norm in a 16-bit DST): x goes out through the writer, lat comes back
// into CB_LAT; F rounds like the stock bf16 ops: a = bf16(lat * C) with the stock 0 * x = +0 rule
// (calculate_sfpu_binary_mul in its bf16 form), out = bf16(addcmul(a, m, S)) (the stock SFPU expression, then RNE).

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
#ifdef OC_EXACT
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/typecast.h"
#endif
#ifndef OC_XPOSE_MM
#include "api/compute/transpose_dest.h"
#endif
#ifdef OC_ZONES  // variant zones: per-stage profiler zones (perf build), off otherwise
#include "tools/profiler/kernel_profiler.hpp"
#define OCZ(n) DeviceZoneScopedN(n)
#else
#define OCZ(n)
#endif

#if defined(OC_EXACT) && defined(TRISC_MATH)
namespace ckernel::sfpu {
// The stock bf16 addcmul (ckernel_sfpu_addcmul.h, fp32_dest_acc_en = false) rounds with SFPSTOCHRND nearest, which
// takes ties away from zero; the typecast's RNE differs from it on exact bf16 midpoints.
template <int ITERATIONS>
inline void oc_round_bf16_nearest() {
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
constexpr uint32_t CB_A = 0, CB_CS = 1, CB_X = 2, CB_SQ = 3, CB_E = 4, CB_PART = 5, CB_ZP = 6, CB_GAM = 7, CB_LAT = 8,
                   CB_C = 9, CB_S = 10, CB_P = 11, CB_PRE = 15, CB_OUT = 16, CB_I = 17, CB_R = 18;
constexpr uint32_t T_ROWS = get_compile_time_arg_val(0) * get_compile_time_arg_val(1);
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
#ifdef OC_EXACT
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
ALWI void rne_bf16(uint32_t dst) {         // the stock typecast fp32 -> bf16 (SFPU RNE), the value kept in the fp32 DST
    typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
    typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(dst);
}
ALWI void addcmul_round_bf16(uint32_t dst) {  // the value kept in the fp32 DST
    MATH((SFPU_UNARY_INIT(unused)));          // plain SFPU address modes (the typecast init programs its own fast path)
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, oc_round_bf16_nearest, (8), dst, VM)));
}
#endif

// copy_init() does not reprogram the unpacker formats: every switch of the copy source between fp32-to-DEST and bf16
// CBs (and back from a matmul) needs a srcA reconfig. Each TRISC runs this control flow, so the tracker stays
// consistent per thread.
uint32_t g_srca = CB_A;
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

    compute_kernel_hw_startup(CB_A, CB_X);

    // ---- A: pooled (bf16)
    cb_wait_front(CB_A, 2);
    cb_wait_front(CB_CS, 2);
    cb_reserve_back(CB_X, 1);
    {
        OCZ("A");
        tile_regs_acquire();
        ld(CB_A, 0, 0);
        ld(CB_CS, 0, 1);
        sub_binary_tile_init();
        OC_BIN(SUB, 0, 1, 0);  // d_kv
        ld(CB_A, 1, 1);
        ld(CB_CS, 1, 2);
        sub_binary_tile_init();
        OC_BIN(SUB, 1, 2, 1);  // d_sc
#ifndef OC_BROKEN_MATH
        {
            OCZ("A_sigmoid");
            sigmoid_tile_init();
            sigmoid_tile<VM>(1);
        }
#endif
#ifdef OC_EXACT
        ld(CB_CS, 0, 2);
        addcmul_tile_init();
        addcmul_tile<DataFormat::Float32>(2, 0, 1, 0, ONE_F32);  // cs_kv + (1 * d_kv) * sigmoid(d_sc)
        rne_bf16(0);                                             // the typecast
#else
        mul_binary_tile_init();
        OC_MUL(0, 1, 0);
        ld(CB_CS, 0, 1);
        add_binary_tile_init();
        OC_BIN(ADD, 1, 0, 0);  // cs_kv + d_kv * sigmoid(d_sc)
#endif
        done(0, CB_X);
    }
    cb_push_back(CB_X, 1);
    cb_pop_front(CB_A, 2);
    cb_pop_front(CB_CS, 2);

#ifdef OC_EXACT
    // ---- B..E on the norm core; the writer ships CB_X there and pushes lat tile j into CB_LAT
    cb_wait_front(CB_LAT, 1);
    cb_reserve_back(CB_PRE, 1);
    tile_regs_acquire();
    ld(CB_LAT, 0, 0);
    done(0, CB_PRE);  // lat_pre = lat (the clone)
    cb_push_back(CB_PRE, 1);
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

    // ---- D: the 16 partials (Z' rows 0..15, row 16 = eps * 512, rows 17..31 zero) -> S/512 + eps -> rstd column
    {
        OCZ("D_wait");
        cb_wait_front(CB_ZP, 1);
    }
    cb_wait_front(CB_GAM, 1);
#ifdef OC_XPOSE_MM
    cb_wait_front(CB_I, 1);
    cb_reserve_back(CB_R, 1);
    mm_setup(CB_E, CB_ZP, 0);
    tile_regs_acquire();
    matmul_tiles(CB_E, CB_ZP, 1, 0, 0);
    rsqrt_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, 8, DST_ACCUM_MODE, false), 0, VectorMode::R));
    done(0, CB_R);
    cb_push_back(CB_R, 1);
    cb_wait_front(CB_R, 1);
    cb_reserve_back(CB_LAT, 1);
    cb_reserve_back(CB_PRE, 1);
    mm_setup(CB_I, CB_R, 1);  // I @ R^T: column 0 = row 0 of R
    tile_regs_acquire();
    matmul_tiles(CB_I, CB_R, 0, 0, 0);
#else
    cb_reserve_back(CB_LAT, 1);
    cb_reserve_back(CB_PRE, 1);
    mm_setup(CB_E, CB_ZP, 0);
    tile_regs_acquire();
    matmul_tiles(CB_E, CB_ZP, 1, 0, 0);
#if defined(OC_DBG) && OC_DBG == 3
    pack_reconfig_data_format(CB_PRE);  // debug: the raw exchange row instead of lat_pre
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_PRE);
    pack_tile(0, CB_LAT);
    tile_regs_release();
    cb_push_back(CB_LAT, 1);
    cb_push_back(CB_PRE, 1);
    tile_regs_acquire();
#endif
    {
        OCZ("D_rsqrt");
        rsqrt_tile_init();
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, 8, DST_ACCUM_MODE, false), 0, VectorMode::R));
    }
    {
        OCZ("D_xpose");
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);
    }
#endif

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
#if defined(OC_DBG) && OC_DBG == 3
    tile_regs_release();
#else
#if defined(OC_DBG) && OC_DBG == 1
    pack_tile(0, CB_LAT);  // debug: rstd column tile
    pack_tile(0, CB_PRE);
#elif defined(OC_DBG) && OC_DBG == 2
    pack_tile(2, CB_LAT);  // debug: gamma as loaded
    pack_tile(2, CB_PRE);
#else
    pack_tile(1, CB_LAT);
    pack_tile(1, CB_PRE);
#endif
    tile_regs_release();
    cb_push_back(CB_LAT, 1);
    cb_push_back(CB_PRE, 1);
#endif
    cb_pop_front(CB_GAM, 1);
    cb_pop_front(CB_X, 1);
    cb_pop_front(CB_ZP, 1);
#ifdef OC_XPOSE_MM
    cb_pop_front(CB_R, 1);
    cb_pop_front(CB_I, 1);
#endif
#endif  // OC_EXACT

    // ---- F: RoPE rows
    OCZ("F");
    cb_wait_front(CB_LAT, 1);
    cb_wait_front(CB_C, 1);
    cb_wait_front(CB_S, 1);
    cb_reserve_back(CB_OUT, 1);
    if (j >= 14) {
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
#ifdef OC_EXACT
    OC_MUL16(0, 1, 0);  // a = bf16(lat * C)
    if (j >= 14) {
        ld(CB_S, 0, 1);
        addcmul_tile_init();
        addcmul_tile<DataFormat::Float32>(0, 2, 1, 0, ONE_F32);  // a + (1 * m) * S
        addcmul_round_bf16(0);
    }  // j < 14: the stock m = 0 tile gives a + 0 * S = a (a is never -0 after the 0 * x rule)
#else
    OC_MUL(0, 1, 0);  // lat * C
    if (j >= 14) {
        ld(CB_S, 0, 1);
        mul_binary_tile_init();
        OC_MUL(2, 1, 2);
        add_binary_tile_init();
        OC_BIN(ADD, 0, 2, 0);
    }
#endif
    done(0, CB_OUT);
    cb_push_back(CB_OUT, 1);
    if (j >= 14) {
        cb_pop_front(CB_P, 1);
    }
    cb_pop_front(CB_C, 1);
    cb_pop_front(CB_S, 1);
    cb_pop_front(CB_LAT, 1);
#ifndef OC_EXACT
    cb_pop_front(CB_E, 2);
#endif
}
