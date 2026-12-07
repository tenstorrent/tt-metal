// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#if defined(TRISC_MATH)
#include "sfpi.h"
#include "llk_math_eltwise_binary_sfpu_params.h"
#include "llk_math_eltwise_unary_sfpu_params.h"

namespace ozaki_sfpu {

using namespace ckernel;

constexpr float slice_rounding_const(uint32_t bits, uint32_t k) {
    return __builtin_bit_cast(float, ((127u + 24u - bits * (k + 1)) << 23) | 0x400000u);
}

inline void set_binop_addr_mods() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}

// Configures Blackhole SFPLOADMACRO templates 2 & 3 for 2-cycle/vector binary ops on FP32 DEST:
//   op == 0: dst_a -= dst_b  (SUB)
//   op == 1: dst_a += dst_b  (ADD)
//   op == 2: dst_a *= dst_b  (MUL)
inline void cfg_binop_macro(const std::uint32_t op) {
    TTI_SFPCONFIG(0, 0xF, 1);
    set_binop_addr_mods();
    if (op == 0) {
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_neg1, p_sfpu::LREG0, 14, 0);
        TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_neg1, p_sfpu::LREG0, 15, 0);
    } else if (op == 1) {
        TTI_SFPADD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG0, 14, 0);
        TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG0, 15, 0);
    } else {
        TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG0, p_sfpu::LCONST_0, 14, 0);
        TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LCONST_0, 15, 0);
    }
    if (op == 2) {
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, ((0x80u | (0u << 3) | 6u) << 8) | 0u);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (((2u << 3) | 3u) << 8) | 0u);
        TTI_SFPCONFIG(0, 4 + 2, 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, ((0x80u | (0u << 3) | 7u) << 8) | 0u);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (((2u << 3) | 3u) << 8) | 0u);
        TTI_SFPCONFIG(0, 4 + 3, 0);
    } else {
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (((0u << 3) | 6u) << 8) | 0u);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (((2u << 3) | 3u) << 8) | 0u);
        TTI_SFPCONFIG(0, 4 + 2, 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (((0u << 3) | 7u) << 8) | 0u);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (((2u << 3) | 3u) << 8) | 0u);
        TTI_SFPCONFIG(0, 4 + 3, 0);
    }
    TTI_SFPCONFIG(0xff0, 8, 1);
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// Executes the configured binary op between DEST tile BASE and BASE + DT.
// REV == false: dst[BASE] op= dst[BASE + DT]
// REV == true:  dst[BASE + DT] op= dst[BASE]
template <int DT, bool REV>
inline void binop_macro_d() {
    constexpr std::uint32_t OFF = DT * 64;
    constexpr std::uint32_t LO = REV ? 0u : OFF;
    constexpr std::uint32_t MO = REV ? OFF : 0u;
    set_binop_addr_mods();
    load_replay_buf<Exec>(0, 12, [] {
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, LO);
        TTI_SFPLOADMACRO((2u << 2) | 0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, MO);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, LO);
        TTI_SFPLOADMACRO((3u << 2) | 1, InstrModLoadStore::DEFAULT, ADDR_MOD_6, MO);
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, LO);
        TTI_SFPLOADMACRO((2u << 2) | 2, InstrModLoadStore::DEFAULT, ADDR_MOD_6, MO);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, LO);
        TTI_SFPLOADMACRO((3u << 2) | 0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, MO);
        TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, LO);
        TTI_SFPLOADMACRO((2u << 2) | 1, InstrModLoadStore::DEFAULT, ADDR_MOD_6, MO);
        TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, LO);
        TTI_SFPLOADMACRO((3u << 2) | 2, InstrModLoadStore::DEFAULT, ADDR_MOD_6, MO);
    });
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 12, 0, 0);
    TTI_REPLAY(0, 4, 0, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// Column-max across all 32 rows of dst[0], taking |x| and broadcasting the per-column max to all 32 rows of dst[0].
template <int DUMMY = 0>
inline void colmax_abs_bcast_dst0() {
    set_binop_addr_mods();
    constexpr std::uint32_t UP[4] = {0, 2, 16, 18};
    constexpr std::uint32_t LO[4] = {32, 34, 48, 50};
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t u = UP[i];
        const std::uint32_t l = LO[i];
        TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, u + 0);
        TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, u + 4);
        TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, u + 8);
        TT_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, u + 12);
        TT_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, l + 0);
        TT_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::DEFAULT, ADDR_MOD_7, l + 4);
        TT_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::DEFAULT, ADDR_MOD_7, l + 8);
        TT_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::DEFAULT, ADDR_MOD_7, l + 12);
        TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG4, p_sfpu::LREG4, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG5, p_sfpu::LREG5, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPABS(0, p_sfpu::LREG7, p_sfpu::LREG7, sfpi::SFPABS_MOD1_FLOAT);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG4, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG5, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG7, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPTRANSP(0, 0, 0, 0);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG2, 0);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
        TTI_SFPTRANSP(0, 0, 0, 0);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, u + 0);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, u + 4);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, u + 8);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, u + 12);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, l + 0);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, l + 4);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, l + 8);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, l + 12);
    }
}

// Given non-negative column-max values in dst[0], computes exact power-of-two scale
// sb = 2^ceil(log2(mx)) (clamped to [2^-126, 2^126]; 1.0 if mx == 0) and exact inv_sb = 1 / sb.
// Writes inv_sb -> dst[1] and sb -> dst[2].
template <int ITERATIONS>
inline void pow2_col_scale_from_dst0() {
    constexpr uint32_t T = 32;  // sfpi vectors per FP32 DEST tile
    constexpr int kMinBits = 0x00800000;  // 2^-126
    constexpr int kMaxBits = 0x7E800000;  // 2^126
    constexpr int kExpMask = 0x7F800000;
    constexpr int kMantMask = 0x007FFFFF;
    constexpr int kInvBias = 0x7F000000;  // 254 << 23
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat mx = sfpi::dst_reg[0];
        sfpi::vFloat sb = 1.0f;
        sfpi::vFloat inv_sb = 1.0f;
        v_if(mx > 0.0f) {
            sfpi::vInt bits = sfpi::as<sfpi::vInt>(mx);
            v_if(bits < kMinBits) { bits = kMinBits; }
            v_endif;
            v_if(bits > kMaxBits) { bits = kMaxBits; }
            v_endif;
            sfpi::vInt exp_bits = bits & kExpMask;
            sfpi::vInt mant_bits = bits & kMantMask;
            sfpi::vInt sb_bits = exp_bits;
            v_if(mant_bits != 0) { sb_bits = exp_bits + 0x00800000; }
            v_endif;
            v_if(sb_bits > kMaxBits) { sb_bits = kMaxBits; }
            v_endif;
            sfpi::vInt inv_bits = kInvBias - sb_bits;
            sb = sfpi::as<sfpi::vFloat>(sb_bits);
            inv_sb = sfpi::as<sfpi::vFloat>(inv_bits);
        }
        v_endif;
        sfpi::dst_reg[1 * T] = inv_sb;
        sfpi::dst_reg[2 * T] = sb;
        sfpi::dst_reg++;
    }
}

// Slices dst[0] into NS fixed-point BITS-bit slices using exact power-of-two inv_sb in dst[1]
// and folds exact power-of-two sb in dst[2] back into every slice (bit-exact in bfloat16).
// Outputs: slices 0 .. NS-2 -> dst[3 .. 3 + NS - 2]; slice NS-1 -> dst[0].
// Preserves dst[1] (inv_sb) and dst[2] (sb) intact.
template <int NS, int BITS>
inline void slice_b_pow2_tile() {
    static_assert(NS >= 1 && NS <= 6, "NS must be in [1, 6]");
    constexpr uint32_t T = 32;
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat inv_sb = sfpi::dst_reg[1 * T];
        sfpi::vFloat sb = sfpi::dst_reg[2 * T];
        sfpi::vFloat r = sfpi::dst_reg[0] * inv_sb;
#pragma GCC unroll 6
        for (int k = 0; k < NS; ++k) {
            sfpi::vFloat c = slice_rounding_const(BITS, k);
            sfpi::vFloat s = r + c;
            s = s - c;
            sfpi::vFloat scaled = s * sb;
            if (k + 1 < NS) {
                sfpi::dst_reg[(3 + k) * T] = scaled;
                r = r - s;
            } else {
                sfpi::dst_reg[0] = scaled;
            }
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ozaki_sfpu
#endif  // TRISC_MATH

#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "sfpi.h"

namespace ozaki_sfpu {

// Two-phase reciprocal-free exact-FP32 GELU (3 rows per coefficient load, matches CPU FP32 erf):
//   phase A (|x| < 2.0):  g = 0.5*x + u * P_A(u), u = x^2
//   phase B (|x| >= 2.0): g = x * (0.5 + sign(x) * P_B(min(|x|, 5.625) - 3.8125))
constexpr int kGelu3Na = 8;
constexpr int kGelu3Nb = 14;
constexpr float kGelu3Cut = 2.0f;
constexpr float kGelu3Xmax = 5.625f;
constexpr float kGelu3Sh = 3.8125f;
constexpr float kGelu3A[kGelu3Na] = {
    3.989422619e-01f, -6.649030000e-02f, 9.973166510e-03f, -1.186553738e-03f,
    1.146679642e-04f, -9.023328857e-06f, 5.327793815e-07f, -1.737863187e-08f};
constexpr float kGelu3B[kGelu3Nb] = {
    4.999312162e-01f, 2.783791570e-04f, -5.306559615e-04f, 6.280199741e-04f, -5.101613933e-04f,
    2.946656023e-04f, -1.191706106e-04f, 3.000639481e-05f, -1.571067742e-06f, -2.380849537e-06f,
    1.065696438e-06f, -1.249460553e-07f, -4.525635688e-08f, 1.235174363e-08f};

template <int NR>
sfpi_inline void gelu3_rows() {
    {  // Phase A: |x| < 2.0
        sfpi::vFloat u0 = sfpi::dst_reg[0];
        u0 = u0 * u0;
        sfpi::vFloat u1 = sfpi::dst_reg[1];
        u1 = u1 * u1;
        sfpi::vFloat u2 = sfpi::dst_reg[NR > 2 ? 2 : 1];
        if constexpr (NR > 2) {
            u2 = u2 * u2;
        }
        sfpi::vFloat p0, p1, p2;
        {
            sfpi::vFloat ct = kGelu3A[kGelu3Na - 1];
            sfpi::vFloat cn = kGelu3A[kGelu3Na - 2];
            p0 = ct * u0 + cn;
            p1 = ct * u1 + cn;
            if constexpr (NR > 2) {
                p2 = ct * u2 + cn;
            }
        }
#pragma GCC unroll 32
        for (int k = kGelu3Na - 3; k >= 0; --k) {
            sfpi::vFloat c = kGelu3A[k];
            p0 = p0 * u0 + c;
            p1 = p1 * u1 + c;
            if constexpr (NR > 2) {
                p2 = p2 * u2 + c;
            }
        }
        p0 = p0 * u0;
        p1 = p1 * u1;
        if constexpr (NR > 2) {
            p2 = p2 * u2;
        }
        {
            sfpi::vFloat v = sfpi::dst_reg[0];
            p0 = v * 0.5f + p0;
            v_if(sfpi::abs(v) < kGelu3Cut) { sfpi::dst_reg[0] = p0; }
            v_endif;
        }
        {
            sfpi::vFloat v = sfpi::dst_reg[1];
            p1 = v * 0.5f + p1;
            v_if(sfpi::abs(v) < kGelu3Cut) { sfpi::dst_reg[1] = p1; }
            v_endif;
        }
        if constexpr (NR > 2) {
            sfpi::vFloat v = sfpi::dst_reg[2];
            p2 = v * 0.5f + p2;
            v_if(sfpi::abs(v) < kGelu3Cut) { sfpi::dst_reg[2] = p2; }
            v_endif;
        }
    }
    {  // Phase B: |x| >= 2.0
        sfpi::vFloat t0 = sfpi::dst_reg[0];
        t0 = sfpi::min(sfpi::abs(t0), kGelu3Xmax) - kGelu3Sh;
        sfpi::vFloat t1 = sfpi::dst_reg[1];
        t1 = sfpi::min(sfpi::abs(t1), kGelu3Xmax) - kGelu3Sh;
        sfpi::vFloat t2 = sfpi::dst_reg[NR > 2 ? 2 : 1];
        if constexpr (NR > 2) {
            t2 = sfpi::min(sfpi::abs(t2), kGelu3Xmax) - kGelu3Sh;
        }
        sfpi::vFloat h0, h1, h2;
        {
            sfpi::vFloat ct = kGelu3B[kGelu3Nb - 1];
            sfpi::vFloat cn = kGelu3B[kGelu3Nb - 2];
            h0 = ct * t0 + cn;
            h1 = ct * t1 + cn;
            if constexpr (NR > 2) {
                h2 = ct * t2 + cn;
            }
        }
#pragma GCC unroll 32
        for (int k = kGelu3Nb - 3; k >= 0; --k) {
            sfpi::vFloat c = kGelu3B[k];
            h0 = h0 * t0 + c;
            h1 = h1 * t1 + c;
            if constexpr (NR > 2) {
                h2 = h2 * t2 + c;
            }
        }
        {
            sfpi::vFloat v = sfpi::dst_reg[0];
            h0 = v * (sfpi::copysgn(h0, v) + 0.5f);
            v_if(sfpi::abs(v) >= kGelu3Cut) { sfpi::dst_reg[0] = h0; }
            v_endif;
        }
        {
            sfpi::vFloat v = sfpi::dst_reg[1];
            h1 = v * (sfpi::copysgn(h1, v) + 0.5f);
            v_if(sfpi::abs(v) >= kGelu3Cut) { sfpi::dst_reg[1] = h1; }
            v_endif;
        }
        if constexpr (NR > 2) {
            sfpi::vFloat v = sfpi::dst_reg[2];
            h2 = v * (sfpi::copysgn(h2, v) + 0.5f);
            v_if(sfpi::abs(v) >= kGelu3Cut) { sfpi::dst_reg[2] = h2; }
            v_endif;
        }
    }
}

template <int ITERATIONS>
inline void gelu3_fp32() {
    static_assert(ITERATIONS == 8);
    gelu3_rows<3>();
    sfpi::dst_reg += 3;
    gelu3_rows<3>();
    sfpi::dst_reg += 3;
    gelu3_rows<2>();
    sfpi::dst_reg += 2;
}

#if defined(TRISC_PACK)
// Runs gelu3_fp32 on one FP32 DEST tile from the pack thread (TRISC_PACK) to overlap GELU with matmul.
inline void t2_begin() {
    using namespace ckernel;
    TTI_SFPCONFIG(0, 0xF, 1);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, 0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

inline void t2_end() {
    using namespace ckernel;
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, 0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

inline void t2_gelu_tile(uint32_t tile) {
    using namespace ckernel;
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, tile * 64);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (int f = 0; f < 4; ++f) {
        gelu3_fp32<8>();
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
#endif  // TRISC_PACK

}  // namespace ozaki_sfpu
#endif  // TRISC_MATH || TRISC_PACK

// Dispatch macros for MATH thread
#define OZ_CFG_SUB() MATH(ozaki_sfpu::cfg_binop_macro(0))
#define OZ_CFG_ADD() MATH(ozaki_sfpu::cfg_binop_macro(1))
#define OZ_CFG_MUL() MATH(ozaki_sfpu::cfg_binop_macro(2))
#define OZ_BINOP_D(BASE, DT, REV) \
    MATH((_llk_math_eltwise_unary_sfpu_params_(ozaki_sfpu::binop_macro_d<DT, REV>, BASE, VectorMode::RC_custom)))
#define OZ_GELU3_TILE(DST) \
    MATH((_llk_math_eltwise_unary_sfpu_params_(ozaki_sfpu::gelu3_fp32<8>, DST, VectorMode::RC)))
#define OZ_COLMAX_BCAST_DST0() \
    MATH((_llk_math_eltwise_unary_sfpu_params_(ozaki_sfpu::colmax_abs_bcast_dst0<0>, 0, VectorMode::RC_custom)))
#define OZ_POW2_SCALE_DST0() \
    MATH((_llk_math_eltwise_unary_sfpu_params_(ozaki_sfpu::pow2_col_scale_from_dst0<8>, 0, VectorMode::RC)))
#define OZ_SLICE_B_POW2(NS, BITS) \
    MATH((_llk_math_eltwise_unary_sfpu_params_(ozaki_sfpu::slice_b_pow2_tile<NS, BITS>, 0, VectorMode::RC)))
