// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: the Bf16 accuracy of exp, silu and softplus on a 32-bit Dest (VecAccuracy::Bf16,
// ext.vec_accuracy_modifier).
//
// A 32-bit Dest normally gets each function's fp32 arithmetic. VecAccuracy::Bf16 asks for LLK 1.0's bf16 arithmetic
// instead (1.0 built without INP_FLOAT32), run on the 32-bit Dest with the fp32 result stored unrounded:
// bf16-accurate (max 1 bf16 ULP), fewer instructions. Three functions have it, all in their exact form:
//
//   exp   the replayed exp_21f body (vec_exp_21f_replayed<Scaled, Fp32 = true>): the 15 instructions of the 16-bit
//         Dest's body without the final SFP_STOCH_RND. Init: vec_exp_init<false> (L12 = 1/ln2, L13 = c2, the
//         stepping address modifier). LLK 1.0: _sfpu_exp_21f_bf16_tti_<false, true, true, 8> with ps_sdpa3's kernel-
//         local ps_exp21_init_ (qwen-investigation ps_sdpa3_compute.cpp:51-76, PS3_EXP21=1), which loads the same
//         L12 / L13 by raw TTI_SFPLOADI / TTI_SFPCONFIG; here that init is the op's own configure.
//   silu  x * sigmoid(x) with the sigmoid's bf16 arm: exp_21f (fp32, c0..c2 hoisted into LRegs, 1/ln2 from Prgm1)
//         and one Newton reciprocal step (Prgm0 = 2.0), the product stored unrounded. Init: vec_silu_init (Prgm0, Prgm1).
//         LLK 1.0: qwen-investigation pg_sfpu_fast.h calculate_fast_silu<8>, which has no init of its own and reads
//         the Prgm0 / Prgm1 that silu_tile_init left behind (a coupling to whatever SFPU op ran last). Here the init
//         runs in front of every call (vec_configure), so no other op's constants can reach it.
//   softplus  LLK 1.0's bf16 softplus (ckernel_sfpu_softplus.h at the run's tt-metal pin, calculate_softplus without
//         INP_FLOAT32, is_fp32_dest_acc_en = true): f(a) = u (1 + u h(u)), u = exp(-a) = 2^(y-127) from a degree-3
//         2^f and one SFPSETEXP, h a degree-3 fit, two Dest vectors per iteration with their chains interleaved, and
//         1.0's run-time choice of loop on the scalars' bits (unit beta with threshold >= 16: no threshold predicate;
//         unit beta; beta > 0; beta < 0). Ported instruction for instruction; the result of every lane is the same
//         fp32 value as 1.0's (P2-EX3a: the gdn port's softplus). This is NOT LLK 2.0's 16-bit Dest softplus
//         (llk_lib/vec/softplus.h, a degree-6 polynomial in a, ported from an older 1.0): Bf16 names 1.0's bf16
//         arithmetic. Init: vec_softplus_bf16_accuracy_init (Prgm0 = -1/ln2, Prgm1 = P1, Prgm2 = H1), 1.0's
//         softplus_init; its reset_counters is vec_configure's.
//
// vec_configure / vec_function_face (llk_lib/vec.h) call vec_bf16_accuracy_init / vec_bf16_accuracy_face when the
// Plan's accuracy is Bf16; the Resolver (resolver/vec.h: vec_has_accuracy) refuses it for anything else.

#pragma once

#include <cstdint>

#include "llk_lib/vec/common.h"
#include "llk_lib/vec/exp.h"
#include "llk_lib/vec/sigmoid.h"
#include "llk_lib/vec/silu.h"
#include "llk_lib/vec/softplus.h"
#include "resolver/vec_function.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// silu's Bf16 arm on Iterations iterations: x * sigmoid(x), the sigmoid's exp_21f and one Newton step, on a 32-bit
/// Dest, stored unrounded. Needs vec_silu_init (Prgm0 = 2.0, Prgm1 = 1/ln2). The fp32 exp's constants are not read
/// by this arm (0.0f, folded away), as in LLK 1.0's calculate_fast_silu.
template <int Iterations>
inline void vec_silu_bf16_iterations()
{
    // exp_21f's constants, loaded once and kept in LRegs for the whole loop.
    sfpi::vFloat c0 = vec_exp_21f_c0, c1 = vec_exp_21f_c1, c2 = vec_exp_21f_c2;
#pragma GCC unroll 8
    for (int d = 0; d < Iterations; d++)
    {
        sfpi::vFloat x   = sfpi::dst_reg[0];
        sfpi::vFloat s   = vec_sigmoid_value<false /*Fp32: the bf16 arm*/>(x, c0, c1, c2, 0.0f, 0.0f, 0.0f);
        sfpi::dst_reg[0] = x * s; // the 32-bit Dest keeps the fp32 product: no rounding to bf16
        sfpi::dst_reg++;
    }
}

// ---- softplus: LLK 1.0's bf16 body (ckernel_sfpu_softplus.h, INP_FLOAT32 not defined) --------------------------------

// -1/ln2 for y = 127 - a/ln2 (fp32, held in Prgm0), and the fp32 exponent bias y is offset by, so k = trunc(y) is the
// biased exponent of u.
constexpr float vec_softplus_bf16acc_neg_one_ln2 = -1.4426950216293334961f;
constexpr float vec_softplus_bf16acc_exp_bias    = 127.0f;
// p(f) ~ 2^f on [0, 1), p(f) = 1 + f (P1 + f (P2 + f P3)); P1 is fp32 (Prgm1), P0, P2, P3 are fp16-exact.
constexpr float vec_softplus_bf16acc_p0 = 1.0f;
constexpr float vec_softplus_bf16acc_p1 = 0.6954193115234375f;
constexpr float vec_softplus_bf16acc_p2 = 0.226318359375f; // 1854 * 2^-13
constexpr float vec_softplus_bf16acc_p3 = 0.078125f;       // 5 * 2^-6
// h(u) = (ln(1+u)/u - 1)/u on [0, 1], degree 3; H1 sits in Prgm2, the others are fp16-exact.
constexpr float vec_softplus_bf16acc_h0 = -0.497802734375f;  // -1019 * 2^-11
constexpr float vec_softplus_bf16acc_h1 = 0.309326171875f;   // 1267 * 2^-12
constexpr float vec_softplus_bf16acc_h2 = -0.1614990234375f; // -1323 * 2^-13
constexpr float vec_softplus_bf16acc_h3 = 0.04315185546875f; // 1414 * 2^-15
/// Dest vectors per iteration: two, their dependent chains interleaved.
constexpr int vec_softplus_bf16acc_vectors_per_iteration = 2;

/// softplus's Bf16 init: the three constants that are not fp16-exact (1.0's softplus_init without INP_FLOAT32).
inline void vec_softplus_bf16_accuracy_init()
{
    sfpi::vConstFloatPrgm0 = vec_softplus_bf16acc_neg_one_ln2;
    sfpi::vConstFloatPrgm1 = vec_softplus_bf16acc_p1;
    sfpi::vConstFloatPrgm2 = vec_softplus_bf16acc_h1;
}

/// beta x, or x itself for a unit beta (1.0's softplus_scale_bf16).
template <bool UnitBeta, typename B>
sfpi_inline sfpi::vFloat vec_softplus_bf16acc_scale(const B beta, const sfpi::vFloat x)
{
    if constexpr (UnitBeta)
    {
        return x;
    }
    else
    {
        return beta * x;
    }
}

/// Two Dest vectors (dst_reg[0], dst_reg[1]) of 1.0's softplus_body_bf16_x2<true /*fp32 Dest*/, ...>: the same
/// operations in the same order, the result unrounded. Does not advance dst_reg.
template <bool PositiveBeta, bool UnitBeta, bool ThresholdPred, typename B, typename CP3 = float, typename CP2 = float>
sfpi_inline void vec_softplus_bf16acc_x2(
    const B beta, const float beta_reciprocal, const float threshold, CP3 cP3 = vec_softplus_bf16acc_p3, CP2 cP2 = vec_softplus_bf16acc_p2)
{
    sfpi::vFloat cBias = vec_softplus_bf16acc_exp_bias;
    sfpi::vFloat y0    = sfpi::setsgn(vec_softplus_bf16acc_scale<UnitBeta>(beta, sfpi::dst_reg[0]), 0) * sfpi::vConstFloatPrgm0 + cBias;
    sfpi::vFloat y1    = sfpi::setsgn(vec_softplus_bf16acc_scale<UnitBeta>(beta, sfpi::dst_reg[1]), 0) * sfpi::vConstFloatPrgm0 + cBias;
    y0                 = sfpi::max(y0, 0.0f);
    y1                 = sfpi::max(y1, 0.0f);
    sfpi::vUInt16 k0   = sfpi::convert<sfpi::vUInt16>(y0, sfpi::RoundMode::Zero);
    sfpi::vUInt16 k1   = sfpi::convert<sfpi::vUInt16>(y1, sfpi::RoundMode::Zero);
    sfpi::vFloat f0    = y0 - sfpi::convert<sfpi::vFloat>(k0, sfpi::RoundMode::Nearest);
    sfpi::vFloat f1    = y1 - sfpi::convert<sfpi::vFloat>(k1, sfpi::RoundMode::Nearest);

    sfpi::vFloat vP3 = cP3;
    sfpi::vFloat vP2 = cP2;
    sfpi::vFloat p0  = f0 * vP3 + vP2;
    sfpi::vFloat p1  = f1 * vP3 + vP2;
    p0               = f0 * p0 + sfpi::vConstFloatPrgm1;
    p1               = f1 * p1 + sfpi::vConstFloatPrgm1;
    p0               = f0 * p0 + vec_softplus_bf16acc_p0;
    p1               = f1 * p1 + vec_softplus_bf16acc_p0;
    sfpi::vFloat u0  = sfpi::setexp(p0, sfpi::as<sfpi::vInt>(k0));
    sfpi::vFloat u1  = sfpi::setexp(p1, sfpi::as<sfpi::vInt>(k1));

    sfpi::vFloat cH3 = vec_softplus_bf16acc_h3;
    sfpi::vFloat cH2 = vec_softplus_bf16acc_h2;
    sfpi::vFloat h0  = u0 * cH3 + cH2;
    sfpi::vFloat h1  = u1 * cH3 + cH2;
    h0               = u0 * h0 + sfpi::vConstFloatPrgm2;
    h1               = u1 * h1 + sfpi::vConstFloatPrgm2;
    sfpi::vFloat cH0 = vec_softplus_bf16acc_h0;
    h0               = u0 * h0 + cH0;
    h1               = u1 * h1 + cH0;
    h0               = u0 * h0 + 1.0f; // q = 1 + u h
    h1               = u1 * h1 + 1.0f;

    // softplus(x) = max(t, 0) / beta + u (q / beta); the linear term is max(x, 0) for beta > 0, min(x, 0) for beta < 0.
    if constexpr (!UnitBeta)
    {
        sfpi::vFloat cRecip = beta_reciprocal;
        h0                  = h0 * cRecip;
        h1                  = h1 * cRecip;
    }
    sfpi::vFloat m0;
    sfpi::vFloat m1;
    if constexpr (PositiveBeta)
    {
        m0 = sfpi::max(sfpi::dst_reg[0], 0.0f);
        m1 = sfpi::max(sfpi::dst_reg[1], 0.0f);
    }
    else
    {
        m0 = sfpi::min(sfpi::dst_reg[0], 0.0f);
        m1 = sfpi::min(sfpi::dst_reg[1], 0.0f);
    }
    sfpi::vFloat r0 = u0 * h0 + m0;
    sfpi::vFloat r1 = u1 * h1 + m1;
    // The 32-bit Dest keeps the fp32 result: no rounding to bf16 (1.0's is_fp32_dest_acc_en = true).
    if constexpr (ThresholdPred)
    {
        sfpi::vFloat thr = threshold;
        v_if (vec_softplus_bf16acc_scale<UnitBeta>(beta, sfpi::dst_reg[0]) <= thr)
        {
            sfpi::dst_reg[0] = r0;
        }
        v_endif;
        v_if (vec_softplus_bf16acc_scale<UnitBeta>(beta, sfpi::dst_reg[1]) <= thr)
        {
            sfpi::dst_reg[1] = r1;
        }
        v_endif;
    }
    else
    {
        sfpi::dst_reg[0] = r0;
        sfpi::dst_reg[1] = r1;
    }
}

/// 1.0's softplus_loop_bf16_x2: beta (or P3 and P2, for a unit beta) loaded into LRegs once for the loop.
template <bool PositiveBeta, bool UnitBeta, bool ThresholdPred, int Iterations>
sfpi_inline void vec_softplus_bf16acc_loop(const float beta, const float beta_reciprocal, const float threshold)
{
    static_assert(Iterations % vec_softplus_bf16acc_vectors_per_iteration == 0, "softplus Bf16: two Dest vectors per iteration");
    if constexpr (UnitBeta)
    {
        sfpi::vFloat cP3 = vec_softplus_bf16acc_p3;
        sfpi::vFloat cP2 = vec_softplus_bf16acc_p2;
        for (int d = 0; d < Iterations / vec_softplus_bf16acc_vectors_per_iteration; d++)
        {
            vec_softplus_bf16acc_x2<true, true, ThresholdPred>(beta, beta_reciprocal, threshold, cP3, cP2);
            sfpi::dst_reg += vec_softplus_bf16acc_vectors_per_iteration;
        }
    }
    else
    {
        sfpi::vFloat beta_v = beta;
        for (int d = 0; d < Iterations / vec_softplus_bf16acc_vectors_per_iteration; d++)
        {
            vec_softplus_bf16acc_x2<PositiveBeta, false, true>(beta_v, beta_reciprocal, threshold);
            sfpi::dst_reg += vec_softplus_bf16acc_vectors_per_iteration;
        }
    }
}

/// softplus's Bf16 arm on Iterations iterations (1.0's calculate_softplus without INP_FLOAT32): beta, 1 / beta and the
/// threshold are FP32 bit patterns; the loop is picked at run time on their bits, as 1.0 does. Unit beta (beta and
/// 1 / beta both 1.0) with a threshold in [16, +inf] stores every lane (exp(-x) < 1.2e-7 above 16: the formula returns
/// x there); beta > 0 is decided on the bits (+0 and NaN excluded, +inf included).
template <int Iterations>
inline void vec_softplus_bf16_iterations(std::uint32_t beta_bits, std::uint32_t beta_reciprocal_bits, std::uint32_t threshold_bits)
{
    const float beta            = vec_float_of(beta_bits);
    const float beta_reciprocal = vec_float_of(beta_reciprocal_bits);
    const float threshold       = vec_float_of(threshold_bits);
    if (beta_bits == 0x3F800000u && beta_reciprocal_bits == 0x3F800000u)
    {
        if (threshold_bits - 0x41800000u <= 0x7F800000u - 0x41800000u)
        {
            vec_softplus_bf16acc_loop<true, true, false, Iterations>(beta, beta_reciprocal, threshold);
        }
        else
        {
            vec_softplus_bf16acc_loop<true, true, true, Iterations>(beta, beta_reciprocal, threshold);
        }
    }
    else if (beta_bits - 1u < 0x7F800000u)
    {
        vec_softplus_bf16acc_loop<true, false, true, Iterations>(beta, beta_reciprocal, threshold);
    }
    else
    {
        vec_softplus_bf16acc_loop<false, false, true, Iterations>(beta, beta_reciprocal, threshold);
    }
}

/// The Bf16 accuracy's part of vec_configure: the init of the 16-bit Dest's body of function F.
template <VecFunction F>
inline void vec_bf16_accuracy_init()
{
    static_assert(F == VecFunction::Exp || F == VecFunction::Silu || F == VecFunction::Softplus, "Bf16 accuracy: exp, silu and softplus only");
    if constexpr (F == VecFunction::Exp)
    {
        vec_exp_init<false /*Fp32: the 16-bit Dest's constants*/>();
    }
    else if constexpr (F == VecFunction::Silu)
    {
        vec_silu_init<false, true>();
    }
    else
    {
        vec_softplus_bf16_accuracy_init();
    }
}

/// The Bf16 accuracy's body of function F on one face (Iterations iterations from the Dest row counter on). exp's
/// scale is a bf16 pattern, multiplied in when Scaled; softplus's scalars (beta, 1 / beta, threshold) are the call's.
template <VecFunction F, bool Scaled, int Iterations, class... Scalars>
inline void vec_bf16_accuracy_face([[maybe_unused]] const std::uint16_t scale_bf16, [[maybe_unused]] Scalars... scalars)
{
    static_assert(F == VecFunction::Exp || F == VecFunction::Silu || F == VecFunction::Softplus, "Bf16 accuracy: exp, silu and softplus only");
    if constexpr (F == VecFunction::Exp)
    {
        vec_exp_21f_replayed<Scaled, true /*Fp32: no bf16 rounding*/, Iterations>(scale_bf16);
    }
    else if constexpr (F == VecFunction::Silu)
    {
        vec_silu_bf16_iterations<Iterations>();
    }
    else
    {
        vec_softplus_bf16_iterations<Iterations>(scalars...);
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD
