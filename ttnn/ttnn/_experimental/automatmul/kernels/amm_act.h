// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul fused activation epilogue (compute kernels; host defines from _hw.act_defines). The activation runs on the
// pack thread over the final Dst tiles, right before they are packed (tt-metal's apply_activation_from_pack,
// bmm_fused_activation.hpp): the pack thread waits for the math thread's Dst, runs the SFPU over the tiles, waits for
// the SFPU, then packs.
//   AMM_SFPU_ACT = KernelActivation, AMM_ACT_P0..2: the op and tt-metal's kernel parameters.
//   AMM_ACT_FAST = 3 (bf16 output only, the host never sets it for an fp32 output): form H (amm_h_rows /
//     amm_gelu_h below: 2^t from a clamped, rounded t + 127 and a cubic, rows software pipelined; erf gelu as
//     x sigmoid(g), g = logit Phi fitted as x Q(x^2)). [M] SFPU cycles per row, FAST = 1 -> 3: silu 31.4 -> 20.9,
//     sigmoid 29.4 -> 19.8, gelu_tanh 35.4 -> 24.2, SwiGLU 16.7 -> 11.4 per computed tile, erf gelu 75.1 -> 30.2.
//   AMM_ACT_FAST = 4 (the default): form H's instructions, bit for bit, in a SFPLOADMACRO co-issue schedule (amm_lm_*
//     below; whole tiles and faces 0-1, the rows form below 16 rows keeps form H). Periods (issue slots per SFPU
//     row, the floor given the 4 instruction templates, the LRegs and the 32-entry replay buffer;
//     qwen38-mm-bw/fp_model/act/HANDOVER.md "A3"): silu 13, sigmoid 12, gelu_tanh 16, SwiGLU 15 per gate / up row pair (7.5 per computed
//     tile), erf gelu 21.
//   (AMM_ACT_FAST = 1 | 2, the exp_21f forms with a degree 3 / 4 polynomial and tt-llk's piecewise erf gelu, were
//   removed: form H is as accurate and 1.5-2.5x cheaper; DESIGN.md 3.)
//   AMM_ACT_HALF = 1, AMM_ACT_ROWS = R (1..16): every output tile holds its valid rows in its top R rows (decode,
//     8/16-row tiles), so the SFPU runs on faces 0-1 only (VectorMode::R) and on the first 2 ceil(R / 4) of each face's
//     8 SFPU rows (one SFPU row = 4 tile rows x 8 columns): 4 ceil(R / 4) of the tile's 32 rows (R <= 4: 1/8 of the
//     work). Faces 2-3 and the rows below R then hold the plain matmul result, which is padding.
//   (A tile-by-tile activate / pack interleave, so the packer packs tile i while the SFPU works on tile i + 1, was
//   measured on QB2 2026-11-18: no gain anywhere (pack ~1-2 % of the SFPU time) and one 1D bit mismatch; removed.)
// AMM_SWIGLU (host define, instead of AMM_SFPU_ACT): the weight's columns are gate / up tile pairs, so Dst tiles 2p and
// 2p + 1 (an even number of tiles per Dst row) hold gate and up of one output tile; the pack thread computes
// silu(gate) * up into tile 2p (one binary SFPU pass) and only the even tiles are packed. The SFPU pattern is
// moe_compute's / minimal_matmul's pack-thread SwiGLU (moe_gpt swiglu_sfpu.h, minimal_matmul swiglu_sfpu.hpp) without
// their clamps / alpha / up + 1; AMM_ACT_FAST and AMM_ACT_HALF / ROWS apply to it as to silu.
// Kernel interface: amm_act::init() before compute_kernel_hw_startup (AMM_SFPU_ACT), amm_act::swiglu_init() after it
// (AMM_SWIGLU), then amm_act::epi_pack<STEP>(n, cb) in place of tile_regs_wait() + the final pack loop (STEP = 2 with
// SwiGLU: every pair packs its gate tile).
#pragma once
#include "api/compute/pack.h"
#include "tt_mm2d_fused_activation.hpp"  // automatmul's copy of ttnn's bmm_fused_activation.hpp (DESIGN.md 2.13)

#ifndef AMM_ACT_HALF
#define AMM_ACT_HALF 0
#endif
#ifndef AMM_ACT_ROWS
#define AMM_ACT_ROWS 16
#endif
#ifndef AMM_ACT_FAST
#define AMM_ACT_FAST 0
#endif
// the SFPI form behind AMM_ACT_FAST = 4 (an op or row count without a macro schedule runs form H)
#if AMM_ACT_FAST == 4
#define AMM_ACT_FH 3
#else
#define AMM_ACT_FH AMM_ACT_FAST
#endif

namespace amm_act {
// SFPU rows per face: all 8, or the 2 ceil(R / 4) that hold tile rows 0 .. R - 1 (faces 0-1 only)
constexpr int IT = AMM_ACT_HALF ? 2 * ((AMM_ACT_ROWS + 3) / 4) : 8;
static_assert(IT >= 1 && IT <= 8, "AMM_ACT_ROWS must be 1..16");
}  // namespace amm_act

#if defined(TRISC_PACK) || defined(TRISC_MATH)
// No tt-llk / ckernel_sfpu_* math helper is called from here: their names and signatures change between tt-metal trees
// (aa12bcf -> 27250736: calculate_gelu_piecewise gained three constant arguments, _sfpu_sigmoid_ / _sfpu_exp_*
// were restructured). What this file needs is written out below; the stock fp32 forms go through the public
// *_tile_pack / *_tile_init_pack API (tt_mm2d_fused_activation.hpp, compute_kernel_api.h) and the SFPU call plumbing
// through the LLK macros (llk_math_eltwise_*_sfpu_macros.h, identical in both trees).
// DESIGN.md "Fused activation".
#include "sfpi.h"
// lltt::replay (the sfpi compiler's replay builtin, the SFPLOADMACRO schedules below): aa12bcf's ckernel.h included
// lltt.h, tt-metal main's (2026-11) no longer does; each tree's own lltt.h matches its sfpi compiler (MAIN, TT1-2).
#include "lltt.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {
constexpr float AMM_NEG_ONE_LN2 = -1.4426950408889634f;
// gelu_tanh: sigmoid(2u) = 1 / (1 + 2^(x (B x^2 + A))), A = -2 sqrt(2/pi) / ln2, B = 0.044715 A
constexpr float AMM_GT_A = -2.3022081852f, AMM_GT_B = -0.10294324160f;

// AMM_ACT_FAST = 3 (form H): 2^f on f in [-0.5, 0.5], P(f) = 1 + f (c1 + f (c2 + f c3)), max rel. error 2^-13.25 (c3
// bf16-exact; qwen38-mm-bw/fp_model/act/a2/fit_exp2h.py)
constexpr float AMM_H_C1 = 0.693292498588562f, AMM_H_C2 = 0.24222175776958466f, AMM_H_C3 = 0.054931640625f;

// FAST 3 (the only SFPI form; tt-metal's form 0 never runs these, but they are instantiated in discarded if-constexpr
// branches of non-template functions, so no static_assert on FAST): Prgm0 = 254 (the clamp's upper bound: SFPSWAP
// against a constant register leaves it intact), Prgm1 = the scale, Prgm2 = c1.
// FAST 3 gelu (erf): Prgm1 = q0 (amm_gelu_h).
constexpr float AMM_G_Q0 = -2.3008861541748047f, AMM_G_Q1 = -0.10671830922365189f, AMM_G_Q2 = 0.0008519209222868085f,
                AMM_G_Q3 = 3.0973864340921864e-05f, AMM_G_Q4 = -1.1101365089416504e-06f;
template <int FAST, bool GELU_TANH, bool GELU = false>
inline void amm_bf_consts() {
    sfpi::vConstFloatPrgm0 = 254.0f;
    sfpi::vConstFloatPrgm1 = GELU ? AMM_G_Q0 : GELU_TANH ? AMM_GT_A : AMM_NEG_ONE_LN2;
    sfpi::vConstFloatPrgm2 = AMM_H_C1;
}

// Form H (AMM_ACT_FAST = 3). sigmoid(x) = 1 / (1 + 2^t), t = -x / ln2 (gelu_tanh: t = x (A + B x^2)), per SFPU row:
//   v = t + 127, clamped to [0, 254] (2 SFPSWAPs: against the zero register and Prgm0, so no constant copy)
//   n = round(v) (SFPSTOCHRND fp32 -> uint8, nearest), nf = float(n) (SFPCAST), S = n << 23 = 2^(n - 127) (SFPSHFT;
//   n = 0 gives S = +0), f = v - nf in [-0.5, 0.5]
//   d = P(f) S + 1 in [1, 1.42 2^127] (finite for every input: v is clamped before f is formed)
//   y = approx_recip(d), e = 1 - d y, s = y + y e (one Newton step; d >= 2^126 gives y = 0, s = 0)
// 9 MAD-unit ops, 2 SWAPs, round, cast, shift, recip, 2 loads (x is reloaded for the product), 1 store: 18 SFPU
// instructions per row against 24 for the removed exp_21f form 1. Every op is a dependent chain, so the rows are
// software pipelined:
// row r's second half (polynomial .. store) is issued interleaved with row r + 1's first half (load .. f), which hides
// the MAD latency and fits 5 working LRegs (3 hold 127, c2, c3). The Dst row advance (TTINCRWC, not an SFPU
// instruction) is issued right after the second SFPSWAP, in the cycle that SFPSWAP keeps from any SFPU instruction
// (AMM_ACT_IL = 2, default). Probe-only: AMM_ACT_IL = 0, one row at a time; 1, the advance at the end of the row.
// [M] QB2 p01t01 2026-11-18 (act_probe, cycles per SFPU row, FAST = 1 -> IL 0 / 1 / 2): silu 31.4 -> 28.4 / 21.8 /
// 20.9, sigmoid 29.4 -> 19.8 (IL 1), gelu_tanh 35.4 -> 25.1 / 24.2, SwiGLU per computed tile 16.7 -> 15.2 / 11.9 /
// 11.4: = the instructions per row + 1 per SFPSWAP + ~0.8.
// OP: 0 silu, 1 sigmoid, 2 gelu_tanh (x sigmoid(2u)), 3 SwiGLU (silu(gate) up; offsets in Dst rows).
#ifndef AMM_ACT_IL
#define AMM_ACT_IL 2
#endif
template <int OP, int IT>
inline void amm_h_rows(const uint g_off, const uint u_off, const uint o_off) {
    // gelu_tanh keeps B (fp32) in an LReg and reloads the bf16-exact c3 per use (one SFPLOADI): 5 working LRegs either way
    constexpr bool GT = OP == 2;
    sfpi::vFloat c127 = 127.0f, c2 = AMM_H_C2, cx = GT ? AMM_GT_B : AMM_H_C3;
    auto c3 = [&]() { return GT ? sfpi::vFloat(AMM_H_C3) : cx; };
    sfpi::vFloat S, f;
    if constexpr (AMM_ACT_IL == 0) {
#pragma GCC unroll 8
        for (int d = 0; d < IT; d++) {
            sfpi::vFloat x = sfpi::dst_reg[g_off];
            sfpi::vFloat v;
            if constexpr (OP == 2) {
                sfpi::vFloat w = x * x;
                w = w * cx + sfpi::vConstFloatPrgm1;
                v = x * w + c127;
            } else {
                v = x * sfpi::vConstFloatPrgm1 + c127;
            }
            v = sfpi::max(v, 0.0f);
            v = sfpi::min(v, sfpi::vFloat(sfpi::vConstFloatPrgm0));
            sfpi::vUInt n = sfpi::vUInt(
                __builtin_rvtt_sfpstochrnd(v.get(), sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8, sfpi::SFPSTOCHRND_RND_NEAREST));
            sfpi::vFloat nf = sfpi::vFloat(__builtin_rvtt_sfpcast(n.get(), sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE));
            S = sfpi::as<sfpi::vFloat>(sfpi::shft(n, 23));
            f = v - nf;
            sfpi::vFloat p = f * c3() + c2;
            p = p * f + sfpi::vConstFloatPrgm2;
            p = p * f + 1.0f;
            p = p * S + 1.0f;
            sfpi::vFloat y = sfpi::approx_recip(p);
            sfpi::vFloat e = 1.0f - p * y;
            y = y * e + y;
            if constexpr (OP == 1) {
                sfpi::dst_reg[o_off] = y;
            } else if constexpr (OP == 3) {
                sfpi::vFloat g = sfpi::dst_reg[g_off];
                g = g * y;
                sfpi::vFloat u = sfpi::dst_reg[u_off];
                sfpi::dst_reg[o_off] = g * u;
            } else {
                x = sfpi::dst_reg[g_off];
                sfpi::dst_reg[o_off] = x * y;
            }
            sfpi::dst_reg++;
        }
        return;
    }
    {  // prologue: the first half of row 0
        sfpi::vFloat v = sfpi::dst_reg[g_off];
        if constexpr (OP == 2) {
            sfpi::vFloat w = v * v;
            w = w * cx + sfpi::vConstFloatPrgm1;
            v = v * w + c127;
        } else {
            v = v * sfpi::vConstFloatPrgm1 + c127;
        }
        v = sfpi::max(v, 0.0f);
        v = sfpi::min(v, sfpi::vFloat(sfpi::vConstFloatPrgm0));
        sfpi::vUInt n =
            sfpi::vUInt(__builtin_rvtt_sfpstochrnd(v.get(), sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8, sfpi::SFPSTOCHRND_RND_NEAREST));
        sfpi::vFloat nf = sfpi::vFloat(__builtin_rvtt_sfpcast(n.get(), sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE));
        S = sfpi::as<sfpi::vFloat>(sfpi::shft(n, 23));
        f = v - nf;
    }
#pragma GCC unroll 8
    for (int d = 0; d < IT; d++) {
        const bool nx = d + 1 < IT;  // row d + 1's first half rides along
        // AMM_ACT_IL = 2: the Dst row advance right after a SFPSWAP; row d is then addressed at -1
        constexpr bool EI = AMM_ACT_IL == 2;
        const int b = (EI && nx) ? -1 : 0;
        sfpi::vFloat v, w;
        sfpi::vUInt n;
        sfpi::vFloat nf;
        sfpi::vFloat p = f * c3() + c2;
        if (nx) {
            v = sfpi::dst_reg[g_off + 1];
        }
        p = p * f + sfpi::vConstFloatPrgm2;
        if (nx) {
            if constexpr (OP == 2) {
                w = v * v;
            } else {
                v = v * sfpi::vConstFloatPrgm1 + c127;
            }
        }
        p = p * f + 1.0f;
        if (nx) {
            if constexpr (OP == 2) {
                w = w * cx + sfpi::vConstFloatPrgm1;
            } else {
                v = sfpi::max(v, 0.0f);
            }
        }
        p = p * S + 1.0f;
        if (nx) {
            if constexpr (OP == 2) {
                v = v * w + c127;
            } else {
                v = sfpi::min(v, sfpi::vFloat(sfpi::vConstFloatPrgm0));
                if constexpr (EI) {
                    sfpi::dst_reg++;
                }
            }
        }
        sfpi::vFloat y = sfpi::approx_recip(p);
        if (nx) {
            if constexpr (OP == 2) {
                v = sfpi::max(v, 0.0f);
                v = sfpi::min(v, sfpi::vFloat(sfpi::vConstFloatPrgm0));
                if constexpr (EI) {
                    sfpi::dst_reg++;
                }
            }
            n = sfpi::vUInt(
                __builtin_rvtt_sfpstochrnd(v.get(), sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8, sfpi::SFPSTOCHRND_RND_NEAREST));
        }
        sfpi::vFloat e = 1.0f - p * y;
        if (nx) {
            nf = sfpi::vFloat(__builtin_rvtt_sfpcast(n.get(), sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE));
        }
        y = y * e + y;
        if (nx) {
            S = sfpi::as<sfpi::vFloat>(sfpi::shft(n, 23));
        }
        if constexpr (OP == 1) {
            sfpi::dst_reg[int(o_off) + b] = y;
            if (nx) {
                f = v - nf;
            }
        } else if constexpr (OP == 3) {
            sfpi::vFloat g = sfpi::dst_reg[int(g_off) + b];
            g = g * y;
            sfpi::vFloat u = sfpi::dst_reg[int(u_off) + b];
            g = g * u;
            if (nx) {
                f = v - nf;  // fills the MAD -> store latency slot
            }
            sfpi::dst_reg[int(o_off) + b] = g;
        } else {
            sfpi::vFloat x = sfpi::dst_reg[int(g_off) + b];
            x = x * y;
            if (nx) {
                f = v - nf;
            }
            sfpi::dst_reg[int(o_off) + b] = x;
        }
        if (!(EI && nx)) {
            sfpi::dst_reg++;
        }
    }
}

template <int ITERATIONS, int FAST>
inline void amm_silu_bf() {
    amm_h_rows<0, ITERATIONS>(0, 0, 0);
}

template <int ITERATIONS, int FAST>
inline void amm_sigmoid_tile_bf() {
    amm_h_rows<1, ITERATIONS>(0, 0, 0);
}

template <int ITERATIONS, int FAST>
inline void amm_gelu_tanh_bf() {
    amm_h_rows<2, ITERATIONS>(0, 0, 0);
}

// erf gelu, form H (AMM_ACT_FAST = 3): gelu(x) = x Phi(x) = x sigmoid(g(x)), g = logit Phi (odd), and
// t = -g / ln2 = x Q(x^2) with Q = q0 + q1 s + .. + q4 s^4: a weighted minimax fit (qwen38-mm-bw/fp_model/act/a2:
// fit_gelu5.py) to 2^-11.6 of relative error in Phi where |gelu| > 1e-3 (|x| <= 3.6), and to 2.6e-7 of absolute error
// in gelu beyond. No clamp on x^2: q4 < 0 makes t grow without bound in |x| with the right sign (Phi -> 0 / 1), and
// the form-H clamp on t + 127 takes it from there (any finite x, including x Q = +-inf). Then the form-H tail
// (amm_h_rows). Emulated (emu_gelu.py): 98.2-98.7 % of bf16 outputs correctly rounded, max 1 ulp, against 99.4 % for
// silu. 28 instructions per row, pipelined: [M] 30.2 cycles per row (one row at a time, AMM_ACT_IL = 0: 38.7).
// LReg 11 (the SFPI compiler's -1.0, never read by this code: checked in the compiled sequences) holds c2 during an
// erf-gelu tile call (amm_gelu_l11_set / _restore around it), so the pipelined form below fits its constants
constexpr sfpi::impl_::LRegFile::vCReg<sfpi::vFloat> amm_l11(11);
inline void amm_gelu_l11_set() {
    static_assert(AMM_H_C2 == 0.24222175776958466f, "the bits below are AMM_H_C2's: 0x3e7808fb");
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x08fb);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x3e78);
    TTI_SFPCONFIG(0, 11, 0);
}
inline void amm_gelu_l11_restore() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xBF80);  // -1.0
    TTI_SFPCONFIG(0, 11, 0);
}

template <int IT>
inline void amm_gelu_h() {
    if constexpr (AMM_ACT_IL == 0) {
        sfpi::vFloat c127 = 127.0f, c2 = AMM_H_C2, q1 = AMM_G_Q1, q2 = AMM_G_Q2, q3 = AMM_G_Q3;
#pragma GCC unroll 8
        for (int d = 0; d < IT; d++) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat s = x * x;
            sfpi::vFloat p = s * AMM_G_Q4 + q3;
            p = p * s + q2;
            p = p * s + q1;
            p = p * s + sfpi::vConstFloatPrgm1;
            sfpi::vFloat v = x * p + c127;
            v = sfpi::max(v, 0.0f);
            v = sfpi::min(v, sfpi::vFloat(sfpi::vConstFloatPrgm0));
            sfpi::dst_reg++;  // in the cycle SFPSWAP keeps from SFPU instructions; the row is now -1
            sfpi::vUInt n = sfpi::vUInt(__builtin_rvtt_sfpstochrnd(
                v.get(), sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8, sfpi::SFPSTOCHRND_RND_NEAREST));
            sfpi::vFloat nf = sfpi::vFloat(__builtin_rvtt_sfpcast(n.get(), sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE));
            sfpi::vFloat S = sfpi::as<sfpi::vFloat>(sfpi::shft(n, 23));
            sfpi::vFloat f = v - nf;
            p = f * AMM_H_C3 + c2;
            p = p * f + sfpi::vConstFloatPrgm2;
            p = p * f + 1.0f;
            p = p * S + 1.0f;
            sfpi::vFloat y = sfpi::approx_recip(p);
            sfpi::vFloat e = 1.0f - p * y;
            y = y * e + y;
            x = sfpi::dst_reg[-1];
            sfpi::dst_reg[-1] = x * y;
        }
        return;
    }
    // rows software pipelined as amm_h_rows: row d's tail (P(f) .. store) with row d + 1's head (x^2, Q, v, f); x is
    // reloaded for x Q and for the product, 127 / c3 / q4 come from SFPLOADI (bf16-exact), c2 from LReg 11: 5 working
    // LRegs (3 hold q1..q3)
    sfpi::vFloat q1 = AMM_G_Q1, q2 = AMM_G_Q2, q3 = AMM_G_Q3;
    sfpi::vFloat S, f;
    {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat s = x * x;
        sfpi::vFloat p = s * AMM_G_Q4 + q3;
        p = p * s + q2;
        p = p * s + q1;
        p = p * s + sfpi::vConstFloatPrgm1;
        x = sfpi::dst_reg[0];
        sfpi::vFloat v = x * p + 127.0f;
        v = sfpi::max(v, 0.0f);
        v = sfpi::min(v, sfpi::vFloat(sfpi::vConstFloatPrgm0));
        sfpi::vUInt n = sfpi::vUInt(
            __builtin_rvtt_sfpstochrnd(v.get(), sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8, sfpi::SFPSTOCHRND_RND_NEAREST));
        sfpi::vFloat nf = sfpi::vFloat(__builtin_rvtt_sfpcast(n.get(), sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE));
        S = sfpi::as<sfpi::vFloat>(sfpi::shft(n, 23));
        f = v - nf;
    }
#pragma GCC unroll 8
    for (int d = 0; d < IT; d++) {
        const bool nx = d + 1 < IT;
        sfpi::vFloat x, s, p, v, nf;
        sfpi::vUInt n;
        sfpi::vFloat t = f * AMM_H_C3 + sfpi::vFloat(amm_l11);
        if (nx) {
            x = sfpi::dst_reg[1];
        }
        t = t * f + sfpi::vConstFloatPrgm2;
        if (nx) {
            s = x * x;
        }
        t = t * f + 1.0f;
        if (nx) {
            p = s * AMM_G_Q4 + q3;
        }
        t = t * S + 1.0f;
        if (nx) {
            p = p * s + q2;
        }
        sfpi::vFloat y = sfpi::approx_recip(t);
        if (nx) {
            p = p * s + q1;
        }
        sfpi::vFloat e = 1.0f - t * y;
        if (nx) {
            p = p * s + sfpi::vConstFloatPrgm1;
        }
        y = y * e + y;
        if (nx) {
            x = sfpi::dst_reg[1];
        }
        sfpi::vFloat o = sfpi::dst_reg[0];
        if (nx) {
            v = x * p + 127.0f;
        }
        o = o * y;
        if (nx) {
            v = sfpi::max(v, 0.0f);
            v = sfpi::min(v, sfpi::vFloat(sfpi::vConstFloatPrgm0));
            sfpi::dst_reg++;  // in the SFPSWAP slot; row d is now -1
            sfpi::dst_reg[-1] = o;
            n = sfpi::vUInt(
                __builtin_rvtt_sfpstochrnd(v.get(), sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8, sfpi::SFPSTOCHRND_RND_NEAREST));
            nf = sfpi::vFloat(__builtin_rvtt_sfpcast(n.get(), sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE));
            S = sfpi::as<sfpi::vFloat>(sfpi::shft(n, 23));
            f = v - nf;
        } else {
            sfpi::dst_reg[0] = o;
            sfpi::dst_reg++;
        }
    }
}

template <int ITERATIONS, int FAST>
inline void amm_gelu_bf() {
    amm_gelu_h<ITERATIONS>();
}

#ifdef AMM_SWIGLU
// silu(gate) * up into out_tile (tiles of 32 SFPU rows in the binary SFPU address space)
template <bool is_fp32_dest_acc_en, int ITERATIONS, int FAST>
inline void calculate_amm_swiglu(const uint gate_tile, const uint up_tile, const uint out_tile) {
    constexpr uint dst_tile_size = 32;
    static_assert(FAST == 0 || FAST == 3, "forms 0 and 3 only (1 / 2 removed)");
    if constexpr (FAST == 3) {
        amm_h_rows<3, ITERATIONS>(gate_tile * dst_tile_size, up_tile * dst_tile_size, out_tile * dst_tile_size);
    } else {
        // AMM_ACT_FAST = 0 (tt-metal's fp32-accurate silu): gate already holds silu(gate) (amm_swiglu_tile ran the public
        // silu_tile_pack on it); this pass multiplies by up
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat gate = sfpi::dst_reg[gate_tile * dst_tile_size];
            sfpi::vFloat up = sfpi::dst_reg[up_tile * dst_tile_size];
            sfpi::vFloat result = up * gate;
            if constexpr (!is_fp32_dest_acc_en) {
                result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            }
            sfpi::dst_reg[out_tile * dst_tile_size] = result;
            sfpi::dst_reg++;
        }
    }
}

// the fast forms' constants from amm_bf_consts (AMM_ACT_FAST = 0: silu_tile_init_pack, amm_act::swiglu_init)
inline void amm_swiglu_init() {
    if constexpr (AMM_ACT_FAST != 0) {
        amm_bf_consts<AMM_ACT_FH, false>();
    }
}
#endif  // AMM_SWIGLU

#if AMM_ACT_FAST == 4
// AMM_ACT_FAST = 4: form H's arithmetic (bit for bit) with SFPLOADMACRO co-issue (qwen38-mm-bw/fp_model/act/HANDOVER.md
// "A3"). A macro loads a Dst row into an LReg and schedules up to one simple, one MAD, one round and one store op on
// that LReg, from 4 instruction templates (tt-isa-documentation SFPLOADMACRO); the issued stream keeps the rest. A
// modulo schedule (period P cycles per row, 2 rows per replayed body with alternating LRegs) found by CP-SAT over
// the unit, latency, template and register rules (a3/sched.py) and checked instruction by instruction in a simulator
// (a3/prog.py: bit-identical to form H on every row, also with random issue bubbles: every delay counts issued SFPU
// instructions). Rows run straight through all n tiles of a call (tile t's 32 SFPU rows are Dst rows 64 t .. 64 t +
// 62); the Dst row advance rides on macro A (ADDR_MOD_6, +2), so the body has no TTINCRWC.
// ---- A3 generated (qwen38-mm-bw/fp_model/act/a3: sched.py -> build.py -> emit.py, gen_block.py) ----
// ==== silu (OP 0): P = 13 cycles per row, 2 rows per replayed body. A loads x: M1 v = K x + 127 (in place), W2 min(v,
// 254); B reloads x: M9 x s -> LReg16 and its store, W1 max(v, 0) of a later row; C (dummy load) M6 d = p S + 1
// silu: templates and macro sequences
inline void amm_lm_silu_config() {
    TTI_SFPSWAP(0, 9, 12, 9);  // template 0
    TTI_SFPMAD(13, 0, 7, 13, 0);  // template 1
    TTI_SFPMAD(5, 0, 9, 14, 0);  // template 2
    TTI_SFPMAD(1, 0, 10, 15, 0);  // template 3
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x853c);  // macro 0: MAD 0x85, simple 0x3c
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0xd6bc);  // macro 1: MAD 0xd6, simple 0xbc
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x6300);  //   store 0x63, round 0x00
    TTI_SFPCONFIG(0, 5, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0xb700);  // macro 2: MAD 0xb7, simple 0x00
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 6, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0xd6bc);  // macro 3: MAD 0xd6, simple 0xbc
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 7, 0);
    // Misc: StoreMod0 0, UsesLoadMod0ForStore for every macro, every unit's delay counts issued instructions
    TTI_SFPCONFIG(0xff0, 8, 1);
    TTI_SFPNOP;
}
inline void amm_lm_silu_consts() {
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_LOWER, 0x08fb);  // c2 = 0.24222175776958466
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_UPPER, 0x3e78);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x42fe);  // c127 = 127.0
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0x3d61);  // c3 = 0.054931640625
    TTI_SFPCONFIG(0, 11, 0);
}
// silu: nrows SFPU rows (even) from the Dst base; 13 cycles per row in the uniform part
inline void amm_lm_silu_rows(const uint32_t nrows) {
    // the uniform body (2 rows, 26 instructions) into replay slots 0 .. 25
    load_replay_buf(0, 26, [] {
        TTI_SFPLOADMACRO(2, 0, ADDR_MOD_6, 0);
        TTI_SFPSHFT(23, 4, 1, 5);
        TTI_SFPMAD(3, 11, 6, 5, 0);
        TTI_SFPLOADMACRO(8, 0, ADDR_MOD_7, 1023);
        TTI_SFPMAD(5, 3, 14, 4, 0);
        TTI_SFPARECIP(0, 0, 5, 0);
        TTI_SFPMAD(4, 3, 10, 4, 0);
        TTI_SFPMAD(0, 5, 10, 0, 1);
        TTI_SFPLOADMACRO(7, 0, ADDR_MOD_7, 1018);
        TTI_SFPMAD(5, 0, 5, 5, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, 2, 0, 2);
        TTI_SFPCAST(0, 3, 0);
        TTI_SFPMAD(10, 3, 2, 2, 1);
        TTI_SFPLOADMACRO(3, 0, ADDR_MOD_6, 0);
        TTI_SFPSHFT(23, 0, 1, 5);
        TTI_SFPMAD(2, 11, 6, 5, 0);
        TTI_SFPLOADMACRO(8, 0, ADDR_MOD_7, 1022);
        TTI_SFPMAD(5, 2, 14, 0, 0);
        TTI_SFPARECIP(0, 4, 5, 0);
        TTI_SFPMAD(0, 2, 10, 0, 0);
        TTI_SFPMAD(4, 5, 10, 4, 1);
        TTI_SFPLOADMACRO(6, 0, ADDR_MOD_7, 1018);
        TTI_SFPMAD(5, 4, 5, 5, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, 3, 4, 2);
        TTI_SFPCAST(4, 2, 0);
        TTI_SFPMAD(10, 2, 3, 3, 1);
    });
    // rows < 0 (their storing macro without its store) up to the first uniform super-iteration
    TTI_SFPLOADMACRO(14, 0, ADDR_MOD_7, 1018);
    lltt::replay(22, 4);
    lltt::replay(0, 8);
    TTI_SFPLOADMACRO(15, 0, ADDR_MOD_7, 1018);
    lltt::replay(9, 12);
    TTI_SFPLOADMACRO(14, 0, ADDR_MOD_7, 1018);
    lltt::replay(22, 4);
    // T_end = 35 + (nrows - 1) 13: full super-iterations, then the tail
    const uint32_t t_end = 35 + (nrows - 1) * 13;
    const uint32_t nfull = (t_end + 1) / 26 - 1;
#pragma GCC unroll 1
    for (uint32_t j = 0; j < nfull; j++) {
        lltt::replay(0, 26);
    }
    lltt::replay(0, 23);
    // drain the scheduled ops (their delays count issued SFPU instructions)
    for (int i = 0; i < 8; i++) {
        TTI_SFPNOP;
    }
}
// ==== sigmoid (OP 1): P = 12 cycles per row, 2 rows per replayed body. A loads x: M1 (in place), W2; B loads the
// row's address (unused x) for the store of s: M8 s = y e + y in place on e (written into R_B by the issued M7), W1 of
// a later row; C (dummy load) M6
// sigmoid: templates and macro sequences
inline void amm_lm_sigmoid_config() {
    TTI_SFPSWAP(0, 9, 12, 9);  // template 0
    TTI_SFPMAD(13, 0, 7, 13, 0);  // template 1
    TTI_SFPMAD(1, 0, 1, 14, 0);  // template 2
    TTI_SFPMAD(4, 0, 10, 15, 0);  // template 3
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x8534);  // macro 0: MAD 0x85, simple 0x34
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x96bc);  // macro 1: MAD 0x96, simple 0xbc
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x2300);  //   store 0x23, round 0x00
    TTI_SFPCONFIG(0, 5, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0xaf00);  // macro 2: MAD 0xaf, simple 0x00
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 6, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x96bc);  // macro 3: MAD 0x96, simple 0xbc
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 7, 0);
    // Misc: StoreMod0 0, UsesLoadMod0ForStore for every macro, every unit's delay counts issued instructions
    TTI_SFPCONFIG(0xff0, 8, 1);
    TTI_SFPNOP;
}
inline void amm_lm_sigmoid_consts() {
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_LOWER, 0x08fb);  // c2 = 0.24222175776958466
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_UPPER, 0x3e78);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x42fe);  // c127 = 127.0
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0x3d61);  // c3 = 0.054931640625
    TTI_SFPCONFIG(0, 11, 0);
}
// sigmoid: nrows SFPU rows (even) from the Dst base; 12 cycles per row in the uniform part
inline void amm_lm_sigmoid_rows(const uint32_t nrows) {
    // the uniform body (2 rows, 24 instructions) into replay slots 0 .. 23
    load_replay_buf(0, 24, [] {
        TTI_SFPLOADMACRO(1, 0, ADDR_MOD_6, 1);
        TTI_SFPSHFT(23, 4, 4, 5);
        TTI_SFPMAD(0, 11, 6, 1, 0);
        TTI_SFPLOADMACRO(11, 0, ADDR_MOD_7, 1022);
        TTI_SFPMAD(1, 0, 14, 3, 0);
        TTI_SFPARECIP(0, 2, 1, 0);
        TTI_SFPMAD(3, 0, 10, 3, 0);
        TTI_SFPLOADMACRO(4, 0, ADDR_MOD_7, 1018);
        TTI_SFPMAD(2, 1, 10, 0, 1);
        TTI_SFP_STOCH_RND(0, 0, 9, 5, 4, 2);
        TTI_SFPCAST(4, 2, 0);
        TTI_SFPMAD(10, 2, 5, 5, 1);
        TTI_SFPLOADMACRO(0, 0, ADDR_MOD_6, 0);
        TTI_SFPSHFT(23, 4, 4, 5);
        TTI_SFPMAD(5, 11, 6, 1, 0);
        TTI_SFPLOADMACRO(10, 0, ADDR_MOD_7, 1022);
        TTI_SFPMAD(1, 5, 14, 2, 0);
        TTI_SFPARECIP(0, 3, 1, 0);
        TTI_SFPMAD(2, 5, 10, 2, 0);
        TTI_SFPLOADMACRO(5, 0, ADDR_MOD_7, 1019);
        TTI_SFPMAD(3, 1, 10, 5, 1);
        TTI_SFP_STOCH_RND(0, 0, 9, 0, 4, 2);
        TTI_SFPCAST(4, 3, 0);
        TTI_SFPMAD(10, 3, 0, 0, 1);
    });
    // rows < 0 (their storing macro without its store) up to the first uniform super-iteration
    TTI_SFPLOADMACRO(13, 0, ADDR_MOD_7, 1019);
    lltt::replay(20, 4);
    lltt::replay(0, 7);
    TTI_SFPLOADMACRO(12, 0, ADDR_MOD_7, 1018);
    lltt::replay(8, 11);
    TTI_SFPLOADMACRO(13, 0, ADDR_MOD_7, 1019);
    lltt::replay(20, 4);
    // T_end = 32 + (nrows - 1) 12: full super-iterations, then the tail
    const uint32_t t_end = 32 + (nrows - 1) * 12;
    const uint32_t nfull = (t_end + 1) / 24 - 1;
#pragma GCC unroll 1
    for (uint32_t j = 0; j < nfull; j++) {
        lltt::replay(0, 24);
    }
    lltt::replay(0, 21);
    // drain the scheduled ops (their delays count issued SFPU instructions)
    for (int i = 0; i < 8; i++) {
        TTI_SFPNOP;
    }
}
// ==== gelu_tanh (OP 2): P = 16 cycles per row, 2 rows per replayed body. A loads x: Mq1 w = x x in place; Mq2 w = w B
// + A issued; A2 reloads x: Mq3 v = x w + 127 in place, W2; B reloads x: M9 -> LReg16 + store, W1 of a later row
// gelu_tanh: templates and macro sequences
inline void amm_lm_gelu_tanh_config() {
    TTI_SFPSWAP(0, 9, 12, 9);  // template 0
    TTI_SFPMAD(3, 0, 9, 13, 0);  // template 1
    TTI_SFPMAD(3, 0, 7, 14, 0);  // template 2
    TTI_SFPMAD(2, 0, 9, 15, 0);  // template 3
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x8d00);  // macro 0: MAD 0x8d, simple 0x00
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x8e2c);  // macro 1: MAD 0x8e, simple 0x2c
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 5, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0xc7b4);  // macro 2: MAD 0xc7, simple 0xb4
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x5300);  //   store 0x53, round 0x00
    TTI_SFPCONFIG(0, 6, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0xc7b4);  // macro 3: MAD 0xc7, simple 0xb4
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 7, 0);
    // Misc: StoreMod0 0, UsesLoadMod0ForStore for every macro, every unit's delay counts issued instructions
    TTI_SFPCONFIG(0xff0, 8, 1);
    TTI_SFPNOP;
}
inline void amm_lm_gelu_tanh_consts() {
    TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_LOWER, 0xd3e8);  // cB = -0.1029432416
    TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_UPPER, 0xbdd2);
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_LOWER, 0x08fb);  // c2 = 0.24222175776958466
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_UPPER, 0x3e78);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x42fe);  // c127 = 127.0
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0x3d61);  // c3 = 0.054931640625
    TTI_SFPCONFIG(0, 11, 0);
}
// gelu_tanh: nrows SFPU rows (even) from the Dst base; 16 cycles per row in the uniform part
inline void amm_lm_gelu_tanh_rows(const uint32_t nrows) {
    // the uniform body (2 rows, 32 instructions) into replay slots 0 .. 31
    load_replay_buf(0, 32, [] {
        TTI_SFPLOADMACRO(3, 0, ADDR_MOD_6, 0);
        TTI_SFPMAD(1, 0, 10, 1, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, 4, 0, 2);
        TTI_SFPARECIP(0, 1, 2, 0);
        TTI_SFPMAD(1, 2, 10, 1, 1);
        TTI_SFPMAD(3, 5, 13, 3, 0);
        TTI_SFPMAD(2, 1, 2, 2, 0);
        TTI_SFPLOADMACRO(9, 0, ADDR_MOD_7, 1018);
        TTI_SFPCAST(0, 2, 0);
        TTI_SFPMAD(10, 2, 4, 4, 1);
        TTI_SFPLOADMACRO(5, 0, ADDR_MOD_7, 1022);
        TTI_SFPMAD(4, 11, 6, 2, 0);
        TTI_SFPSHFT(23, 0, 0, 5);
        TTI_SFPMAD(2, 4, 14, 2, 0);
        TTI_SFPNOP;
        TTI_SFPMAD(2, 4, 10, 4, 0);
        TTI_SFPLOADMACRO(3, 0, ADDR_MOD_6, 0);
        TTI_SFPMAD(4, 0, 10, 4, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, 1, 0, 2);
        TTI_SFPARECIP(0, 4, 2, 0);
        TTI_SFPMAD(4, 2, 10, 4, 1);
        TTI_SFPMAD(3, 5, 13, 3, 0);
        TTI_SFPMAD(2, 4, 2, 2, 0);
        TTI_SFPLOADMACRO(8, 0, ADDR_MOD_7, 1019);
        TTI_SFPCAST(0, 2, 0);
        TTI_SFPMAD(10, 2, 1, 2, 1);
        TTI_SFPLOADMACRO(4, 0, ADDR_MOD_7, 1023);
        TTI_SFPMAD(2, 11, 6, 1, 0);
        TTI_SFPSHFT(23, 0, 0, 5);
        TTI_SFPMAD(1, 2, 14, 1, 0);
        TTI_SFPNOP;
        TTI_SFPMAD(1, 2, 10, 1, 0);
    });
    // rows < 0 (their storing macro without its store) up to the first uniform super-iteration
    lltt::replay(0, 7);
    TTI_SFPLOADMACRO(13, 0, ADDR_MOD_7, 1018);
    lltt::replay(8, 15);
    TTI_SFPLOADMACRO(12, 0, ADDR_MOD_7, 1019);
    lltt::replay(24, 8);
    // T_end = 39 + (nrows - 1) 16: full super-iterations, then the tail
    const uint32_t t_end = 39 + (nrows - 1) * 16;
    const uint32_t nfull = (t_end + 1) / 32 - 1;
#pragma GCC unroll 1
    for (uint32_t j = 0; j < nfull; j++) {
        lltt::replay(0, 32);
    }
    lltt::replay(0, 24);
    // drain the scheduled ops (their delays count issued SFPU instructions)
    for (int i = 0; i < 8; i++) {
        TTI_SFPNOP;
    }
}
// ==== swiglu (OP 3): P = 15 cycles per row, 2 rows per replayed body. A loads g: M1 in place, W1; U loads u (+64 Dst
// rows): M9a o1 = s u in place; B reloads g: M9b o1 g -> LReg16 + store into the gate row, W2
// swiglu: templates and macro sequences
inline void amm_lm_swiglu_config() {
    TTI_SFPSWAP(0, 9, 12, 9);  // template 0
    TTI_SFPMAD(13, 0, 7, 13, 0);  // template 1
    TTI_SFPMAD(4, 0, 9, 14, 0);  // template 2
    TTI_SFPMAD(5, 0, 9, 15, 0);  // template 3
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x8594);  // macro 0: MAD 0x85, simple 0x94
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0xbe00);  // macro 1: MAD 0xbe, simple 0x00
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 5, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0xcf34);  // macro 2: MAD 0xcf, simple 0x34
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x5b00);  //   store 0x5b, round 0x00
    TTI_SFPCONFIG(0, 6, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0xcf34);  // macro 3: MAD 0xcf, simple 0x34
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 7, 0);
    // Misc: StoreMod0 0, UsesLoadMod0ForStore for every macro, every unit's delay counts issued instructions
    TTI_SFPCONFIG(0xff0, 8, 1);
    TTI_SFPNOP;
}
inline void amm_lm_swiglu_consts() {
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_LOWER, 0x08fb);  // c2 = 0.24222175776958466
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_UPPER, 0x3e78);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x42fe);  // c127 = 127.0
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0x3d61);  // c3 = 0.054931640625
    TTI_SFPCONFIG(0, 11, 0);
}
// swiglu: nrows SFPU rows (even) from the Dst base; 15 cycles per row in the uniform part
inline void amm_lm_swiglu_rows(const uint32_t nrows) {
    // the uniform body (2 rows, 30 instructions) into replay slots 0 .. 29
    load_replay_buf(0, 30, [] {
        TTI_SFPLOADMACRO(2, 0, ADDR_MOD_6, 0);
        TTI_SFPSHFT(23, 0, 0, 5);
        TTI_SFPMAD(1, 3, 14, 1, 0);
        TTI_SFPNOP;
        TTI_SFPMAD(1, 3, 10, 1, 0);
        TTI_SFPLOADMACRO(5, 0, ADDR_MOD_7, 61);
        TTI_SFPMAD(1, 0, 10, 1, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, 2, 0, 2);
        TTI_SFPARECIP(0, 1, 4, 0);
        TTI_SFPMAD(1, 4, 10, 1, 1);
        TTI_SFPCAST(0, 3, 0);
        TTI_SFPMAD(4, 1, 4, 4, 0);
        TTI_SFPMAD(10, 3, 2, 2, 1);
        TTI_SFPLOADMACRO(9, 0, ADDR_MOD_7, 1020);
        TTI_SFPMAD(2, 11, 6, 4, 0);
        TTI_SFPLOADMACRO(1, 0, ADDR_MOD_6, 0);
        TTI_SFPSHFT(23, 0, 3, 5);
        TTI_SFPMAD(4, 2, 14, 0, 0);
        TTI_SFPNOP;
        TTI_SFPMAD(0, 2, 10, 0, 0);
        TTI_SFPLOADMACRO(5, 0, ADDR_MOD_7, 61);
        TTI_SFPMAD(0, 3, 10, 2, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, 1, 0, 2);
        TTI_SFPARECIP(0, 2, 3, 0);
        TTI_SFPMAD(2, 3, 10, 4, 1);
        TTI_SFPCAST(0, 2, 0);
        TTI_SFPMAD(3, 4, 3, 4, 0);
        TTI_SFPMAD(10, 2, 1, 3, 1);
        TTI_SFPLOADMACRO(10, 0, ADDR_MOD_7, 1020);
        TTI_SFPMAD(3, 11, 6, 1, 0);
    });
    // rows < 0 (their storing macro without its store) up to the first uniform super-iteration
    TTI_SFPLOADMACRO(14, 0, ADDR_MOD_7, 1020);
    lltt::replay(29, 1);
    lltt::replay(0, 13);
    TTI_SFPLOADMACRO(13, 0, ADDR_MOD_7, 1020);
    lltt::replay(14, 16);
    // T_end = 28 + (nrows - 1) 15: full super-iterations, then the tail
    const uint32_t t_end = 28 + (nrows - 1) * 15;
    const uint32_t nfull = (t_end + 1) / 30 - 1;
#pragma GCC unroll 1
    for (uint32_t j = 0; j < nfull; j++) {
        lltt::replay(0, 30);
    }
    lltt::replay(0, 14);
    // drain the scheduled ops (their delays count issued SFPU instructions)
    for (int i = 0; i < 8; i++) {
        TTI_SFPNOP;
    }
}
// ==== gelu (OP 4): P = 21 cycles per row, 1 rows per replayed body. A loads x: Mg1 s = x x in place; Horner q4 .. q0
// issued; A2 reloads x: Mg6 v = x p + 127 in place, W2; B reloads x: M9 -> LReg16 + store, W1 of a later row; 127, c3,
// q4 by SFPLOADI
// gelu: templates and macro sequences
inline void amm_lm_gelu_config() {
    TTI_SFPSWAP(0, 9, 12, 9);  // template 0
    TTI_SFPMAD(2, 0, 9, 13, 0);  // template 1
    TTI_SFPMAD(1, 0, 2, 14, 0);  // template 2
    TTI_SFPMAD(2, 0, 9, 15, 0);  // template 3
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x8d00);  // macro 0: MAD 0x8d, simple 0x00
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x8634);  // macro 1: MAD 0x86, simple 0x34
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 5, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0xc7a4);  // macro 2: MAD 0xc7, simple 0xa4
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x5300);  //   store 0x53, round 0x00
    TTI_SFPCONFIG(0, 6, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0xc7a4);  // macro 3: MAD 0xc7, simple 0xa4
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000);  //   store 0x00, round 0x00
    TTI_SFPCONFIG(0, 7, 0);
    // Misc: StoreMod0 0, UsesLoadMod0ForStore for every macro, every unit's delay counts issued instructions
    TTI_SFPCONFIG(0xff0, 8, 1);
    TTI_SFPNOP;
}
inline void amm_lm_gelu_consts() {
    TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_LOWER, 0xe9ef);  // q3 = 3.0973864340921864e-05
    TTI_SFPLOADI(5, sfpi::SFPLOADI_MOD0_UPPER, 0x3801);
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_LOWER, 0x5372);  // q2 = 0.0008519209222868085
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_UPPER, 0x3a5f);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_LOWER, 0x8f21);  // q1 = -0.10671830922365189
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_UPPER, 0xbdda);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x08fb);  // c2 = 0.24222175776958466
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x3e78);
    TTI_SFPCONFIG(0, 11, 0);
}
// gelu: nrows SFPU rows (even) from the Dst base; 21 cycles per row in the uniform part
inline void amm_lm_gelu_rows(const uint32_t nrows) {
    // the uniform body (1 rows, 21 instructions) into replay slots 0 .. 20
    load_replay_buf(0, 21, [] {
        TTI_SFPLOADMACRO(2, 0, ADDR_MOD_6, 0);
        TTI_SFPMAD(1, 3, 14, 1, 0);
        TTI_SFPSHFT(23, 4, 4, 5);
        TTI_SFPMAD(1, 3, 10, 1, 0);
        TTI_SFPLOADI(3, 0, 0xb595);
        TTI_SFPMAD(2, 3, 5, 3, 0);
        TTI_SFPMAD(1, 4, 10, 4, 0);
        TTI_SFPMAD(3, 2, 6, 1, 0);
        TTI_SFPARECIP(0, 4, 3, 0);
        TTI_SFPMAD(1, 2, 7, 1, 0);
        TTI_SFPMAD(4, 3, 10, 4, 1);
        TTI_SFPMAD(1, 2, 13, 1, 0);
        TTI_SFPMAD(3, 4, 3, 2, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, 0, 4, 2);
        TTI_SFPCAST(4, 3, 0);
        TTI_SFPMAD(10, 3, 0, 3, 1);
        TTI_SFPLOADMACRO(8, 0, ADDR_MOD_7, 1018);
        TTI_SFPLOADI(2, 0, 0x42fe);
        TTI_SFPLOADMACRO(4, 0, ADDR_MOD_7, 1022);
        TTI_SFPLOADI(1, 0, 0x3d61);
        TTI_SFPMAD(3, 1, 11, 1, 0);
    });
    // rows < 0 (their storing macro without its store) up to the first uniform super-iteration
    lltt::replay(0, 16);
    TTI_SFPLOADMACRO(12, 0, ADDR_MOD_7, 1018);
    lltt::replay(17, 4);
    lltt::replay(0, 16);
    TTI_SFPLOADMACRO(12, 0, ADDR_MOD_7, 1018);
    lltt::replay(17, 4);
    // T_end = 58 + (nrows - 1) 21: full super-iterations, then the tail
    const uint32_t t_end = 58 + (nrows - 1) * 21;
    const uint32_t nfull = (t_end + 1) / 21 - 2;
#pragma GCC unroll 1
    for (uint32_t j = 0; j < nfull; j++) {
        lltt::replay(0, 21);
    }
    lltt::replay(0, 17);
    // drain the scheduled ops (their delays count issued SFPU instructions)
    for (int i = 0; i < 8; i++) {
        TTI_SFPNOP;
    }
}
template <int OP>
inline void amm_lm_config() {
    if constexpr (OP == 0) {
        amm_lm_silu_config();
    } else if constexpr (OP == 1) {
        amm_lm_sigmoid_config();
    } else if constexpr (OP == 2) {
        amm_lm_gelu_tanh_config();
    } else if constexpr (OP == 3) {
        amm_lm_swiglu_config();
    } else if constexpr (OP == 4) {
        amm_lm_gelu_config();
    }
}
template <int OP>
inline void amm_lm_consts() {
    if constexpr (OP == 0) {
        amm_lm_silu_consts();
    } else if constexpr (OP == 1) {
        amm_lm_sigmoid_consts();
    } else if constexpr (OP == 2) {
        amm_lm_gelu_tanh_consts();
    } else if constexpr (OP == 3) {
        amm_lm_swiglu_consts();
    } else if constexpr (OP == 4) {
        amm_lm_gelu_consts();
    }
}
template <int OP>
inline void amm_lm_rows(const uint32_t nrows) {
    if constexpr (OP == 0) {
        amm_lm_silu_rows(nrows);
    } else if constexpr (OP == 1) {
        amm_lm_sigmoid_rows(nrows);
    } else if constexpr (OP == 2) {
        amm_lm_gelu_tanh_rows(nrows);
    } else if constexpr (OP == 3) {
        amm_lm_swiglu_rows(nrows);
    } else if constexpr (OP == 4) {
        amm_lm_gelu_rows(nrows);
    }
}
// ---- A3 generated end ----

// once per kernel (amm_act::init / swiglu_init, after the stock init): LaneConfig 0 (an SFPU instruction with VD >= 12
// then writes instruction template VD - 12 instead of executing), the op's templates and macro sequences
template <int OP>
inline void amm_lm_init() {
    TTI_SFPCONFIG(0, 0xF, 1);
    TTI_SFPNOP;
    amm_lm_config<OP>();
}
// one call: nrows SFPU rows from Dst tile tile0 on (rows of consecutive tiles are consecutive: tile t's 32 rows are
// Dst rows 64 t .. 64 t + 62); the per-call constants (working LRegs and LReg11), ADDR_MOD_6 = +2 Dst rows
template <int OP>
inline void amm_lm_call(const uint32_t tile0, const uint32_t nrows) {
    _llk_math_eltwise_sfpu_start_(tile0);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    amm_lm_consts<OP>();
    amm_lm_rows<OP>(nrows);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);  // LReg11 back to -1.0 (the SFPI compiler's constant)
    TTI_SFPCONFIG(0, 11, 0);
    _llk_math_eltwise_sfpu_done_();
}
#endif  // AMM_ACT_FAST == 4
}  // namespace ckernel::sfpu

#ifdef AMM_SWIGLU
namespace ckernel {
inline void amm_swiglu_tile_init() {
    llk_math_eltwise_binary_sfpu_init<SfpuType::unused>(ckernel::sfpu::amm_swiglu_init);
}

inline void amm_swiglu_tile(uint32_t gate_tile, uint32_t up_tile, uint32_t out_tile) {
    constexpr ::ckernel::VectorMode vm = AMM_ACT_HALF ? ::ckernel::VectorMode::R : ::ckernel::VectorMode::RC;
    if constexpr (AMM_ACT_FH == 3) {
        // form H with the Dst base on the gate tile: the up / out offsets are compile-time constants, so every SFPLOAD /
        // SFPSTORE address is static and the row sequence replays (up = gate + 1, out = gate: the only call pattern)
        _llk_math_eltwise_sfpu_start_(gate_tile);
        _llk_math_eltwise_sfpu_apply_vector_mode_([]() { ckernel::sfpu::amm_h_rows<3, amm_act::IT>(0, 32, 0); }, vm);
        _llk_math_eltwise_sfpu_done_();
        return;
    }
    if constexpr (AMM_ACT_FH == 0) {
        silu_tile_pack(gate_tile);  // tt-metal's fp32-accurate silu, whole tile (public API: no row restriction)
    }
    SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_amm_swiglu,
        (DST_ACCUM_MODE, amm_act::IT, AMM_ACT_FH),
        gate_tile,
        up_tile,
        out_tile,
        vm);
}
}  // namespace ckernel
#endif  // AMM_SWIGLU
#endif  // TRISC_PACK || TRISC_MATH

namespace amm_act {
// the pack thread's wait for the math thread's Dst, with the SFPU pointed at the packer's Dst half
FORCE_INLINE void dst_begin() {
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
}

// packs issued after this wait for the SFPU work issued before it
FORCE_INLINE void sfpu_done() { PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)); }
}  // namespace amm_act

#ifdef AMM_SWIGLU
namespace amm_act {
// AMM_ACT_FAST = 4: SwiGLU's macro schedule (OP 3) for whole tiles (32 rows per pair) or faces 0-1 (16); fewer rows:
// form H
constexpr bool SWIGLU_LM = AMM_ACT_FAST == 4 && (!AMM_ACT_HALF || IT == 8);

// once, after compute_kernel_hw_startup (nothing else on the pack thread reprograms the SFPU)
FORCE_INLINE void swiglu_init() {
    if constexpr (AMM_ACT_FAST == 0) {
        silu_tile_init_pack();  // the fp32-accurate silu's own init contract (whatever the tree's silu needs)
    }
    PACK((ckernel::amm_swiglu_tile_init()));
#if AMM_ACT_FAST == 4
    if constexpr (SWIGLU_LM) {
        PACK((ckernel::sfpu::amm_lm_init<3>()));
    }
#endif
}

// pair i, i + 1 -> tile i
FORCE_INLINE void swiglu_tile(uint32_t i) {
#if AMM_ACT_FAST == 4
    if constexpr (SWIGLU_LM) {
        PACK((ckernel::sfpu::amm_lm_call<3>(i, AMM_ACT_HALF ? 16 : 32)));
        return;
    }
#endif
    PACK((ckernel::amm_swiglu_tile(i, i + 1, i)));
}

// replaces tile_regs_wait() before the final pack of n Dst tiles (n even: gate / up pairs 2p, 2p + 1 -> tile 2p)
FORCE_INLINE void swiglu_wait_dst(uint32_t n) {
    dst_begin();
    for (uint32_t i = 0; i < n; i += 2) {
        swiglu_tile(i);
    }
    sfpu_done();
}
}  // namespace amm_act

#define AMM_WAIT_DST_SWIGLU(n) amm_act::swiglu_wait_dst(n)
#endif  // AMM_SWIGLU

#ifdef AMM_SFPU_ACT
#define AMM_ACT_T static_cast<ttnn::operations::matmul::KernelActivation>(AMM_SFPU_ACT)

namespace amm_act {
using ttnn::operations::matmul::KernelActivation;

// the host sets AMM_ACT_FAST only for these (accurate / non-approximate tt-metal forms with a bf16-grade counterpart)
template <KernelActivation ACT, uint32_t P0, uint32_t P1>
constexpr bool has_fast() {
    return AMM_ACT_FAST != 0 &&
           (ACT == KernelActivation::SILU || (ACT == KernelActivation::GELU && P0 == 0) ||
            (ACT == KernelActivation::GELU_TANH && P0 == 0) ||
            (ACT == KernelActivation::SIGMOID && P0 == 0 && P1 == 0));
}

#if defined(TRISC_PACK) || defined(TRISC_MATH)
// one tile, the bf16-grade forms
template <KernelActivation ACT>
FORCE_INLINE void apply_fast(uint32_t i) {
    constexpr int F = AMM_ACT_FH;
    constexpr VectorMode vm = AMM_ACT_HALF ? VectorMode::R : VectorMode::RC;
    if constexpr (ACT == KernelActivation::SILU) {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, amm_silu_bf, (IT, F), i, vm);
    } else if constexpr (ACT == KernelActivation::SIGMOID) {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, amm_sigmoid_tile_bf, (IT, F), i, vm);
    } else if constexpr (ACT == KernelActivation::GELU_TANH) {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, amm_gelu_tanh_bf, (IT, F), i, vm);
    } else if constexpr (ACT == KernelActivation::GELU) {
        if constexpr (F == 3 && AMM_ACT_IL != 0) {
            ckernel::sfpu::amm_gelu_l11_set();
        }
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, amm_gelu_bf, (IT, F), i, vm);
        if constexpr (F == 3 && AMM_ACT_IL != 0) {
            ckernel::sfpu::amm_gelu_l11_restore();
        }
    }
}
#endif

// the activation on Dst tile i (pack thread)
template <KernelActivation ACT, uint32_t P0, uint32_t P1, uint32_t P2>
FORCE_INLINE void apply_tile(uint32_t i) {
    if constexpr (has_fast<ACT, P0, P1>()) {
        PACK((apply_fast<ACT>(i)));
#if AMM_ACT_HALF
    } else if constexpr (ACT == KernelActivation::SILU) {
        // NAT15 (DESIGN.md 2.75): tt-metal's own silu (silu_tile_pack's calculate_silu, the same code and iterations)
        // on faces 0-1 only (VectorMode::R): the host sets AMM_ACT_HALF for it only on [32, 16] output tiles, whose
        // two faces are Dst faces 0-1 (hw::act_half_t16); faces 2-3 hold no output
        PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 8), i, VectorMode::R)));
#endif
    } else {
        // tt-metal's own forms through its public pack API: whole tile (the host prices them so: _hw.act_half)
        ActivationApplyHelper<ACT, P0, P1, P2>::apply(i);
    }
}

// AMM_ACT_FAST = 4: the op's macro schedule (amm_lm_*), or -1 (form H). Whole tiles run as one stream of 32 n rows;
// faces 0-1 (16 rows per tile) tile by tile; the rows form below 16 rows keeps form H (the pipeline fill would
// cost more than it saves on 4-12 rows)
template <KernelActivation ACT, uint32_t P0, uint32_t P1>
constexpr int lm_op() {
#if AMM_ACT_FAST == 4
    if constexpr (has_fast<ACT, P0, P1>() && (!AMM_ACT_HALF || IT == 8)) {
        if constexpr (ACT == KernelActivation::SILU) {
            return 0;
        } else if constexpr (ACT == KernelActivation::SIGMOID) {
            return 1;
        } else if constexpr (ACT == KernelActivation::GELU_TANH) {
            return 2;
        } else if constexpr (ACT == KernelActivation::GELU) {
            return 4;
        }
    }
#endif
    return -1;
}

// the activation on Dst tiles 0 .. n - 1 (pack thread)
template <KernelActivation ACT, uint32_t P0, uint32_t P1, uint32_t P2>
FORCE_INLINE void apply_tiles(uint32_t n) {
    constexpr int OP = lm_op<ACT, P0, P1>();
    if constexpr (OP >= 0) {
#if AMM_ACT_FAST == 4
        if constexpr (AMM_ACT_HALF) {
            for (uint32_t i = 0; i < n; i++) {
                PACK((ckernel::sfpu::amm_lm_call<OP>(i, 16)));
            }
        } else {
            PACK((ckernel::sfpu::amm_lm_call<OP>(0, 32 * n)));
        }
#endif
    } else {
        for (uint32_t i = 0; i < n; i++) {
            apply_tile<ACT, P0, P1, P2>(i);
        }
    }
}

// replaces tile_regs_wait() before the final pack of n Dst tiles (all activated first; act_probe's SFPU-only pass)
template <KernelActivation ACT, uint32_t P0, uint32_t P1, uint32_t P2>
FORCE_INLINE void wait_dst_apply(uint32_t n) {
    dst_begin();
    apply_tiles<ACT, P0, P1, P2>(n);
    sfpu_done();
}

// before compute_kernel_hw_startup, as tt-metal's bmm kernels; the fast forms' constants after the stock init
FORCE_INLINE void init() {
    ActivationInitHelper<AMM_ACT_T, AMM_ACT_P0, AMM_ACT_P1>::init();
    if constexpr (has_fast<AMM_ACT_T, AMM_ACT_P0, AMM_ACT_P1>()) {
        PACK((ckernel::sfpu::amm_bf_consts<
               AMM_ACT_FH,
               AMM_ACT_T == KernelActivation::GELU_TANH,
               AMM_ACT_T == KernelActivation::GELU>()));
    }
#if AMM_ACT_FAST == 4
    constexpr int OP = lm_op<AMM_ACT_T, AMM_ACT_P0, AMM_ACT_P1>();
    if constexpr (OP >= 0) {
        PACK((ckernel::sfpu::amm_lm_init<OP>()));
    }
#endif
}
}  // namespace amm_act

#define AMM_WAIT_DST_ACT(n) amm_act::wait_dst_apply<AMM_ACT_T, AMM_ACT_P0, AMM_ACT_P1, AMM_ACT_P2>(n)
#endif  // AMM_SFPU_ACT

#if defined(AMM_SFPU_ACT) || defined(AMM_SWIGLU)
namespace amm_act {
// the epilogue on Dst tile i: the activation (STEP 1) or the SwiGLU fold of pair i, i + 1 (STEP 2)
template <uint32_t STEP>
FORCE_INLINE void epi_tile(uint32_t i) {
#if defined(AMM_SWIGLU)
    swiglu_tile(i);
#else
    apply_tile<AMM_ACT_T, AMM_ACT_P0, AMM_ACT_P1, AMM_ACT_P2>(i);
#endif
}

// in place of tile_regs_wait() + the final pack of n Dst tiles to cb (every STEP-th tile; OOO: to tile index i / STEP
// of the reserved region, act_probe): all tiles through the SFPU, then the packs
template <uint32_t STEP, bool OOO = false>
FORCE_INLINE void epi_pack(uint32_t n, uint32_t cb) {
    dst_begin();
#if defined(AMM_SWIGLU)
    for (uint32_t i = 0; i < n; i += STEP) {
        epi_tile<STEP>(i);
    }
#else
    apply_tiles<AMM_ACT_T, AMM_ACT_P0, AMM_ACT_P1, AMM_ACT_P2>(n);
#endif
    sfpu_done();
    for (uint32_t i = 0; i < n; i += STEP) {
        pack_tile<OOO>(i, cb, i / STEP);
    }
}
#if !defined(AMM_SWIGLU)
// NAT19 (amm_rm.h, a row-major output): epi_pack without its packs: in place of tile_regs_wait(); the caller packs the n
// tiles itself (untilized) and releases Dst
FORCE_INLINE void epi_apply(uint32_t n) {
    dst_begin();
    apply_tiles<AMM_ACT_T, AMM_ACT_P0, AMM_ACT_P1, AMM_ACT_P2>(n);
    sfpu_done();
}
#endif
}  // namespace amm_act
#endif
