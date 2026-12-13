// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_gelu_tanh: GELU with the tanh approximation, 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) (1.0's
// gelu_tanh_tile, fast = false; torch's gelu(approximate="tanh")). The arithmetic is 1.0's, operation for
// operation, so the result is bit-exact with it:
//   32-bit Dest  the FP32 form: u = sqrt(2/pi) * x * (0.044715 * x^2 + 1), tanh(u) by 1.0's accurate FP32 tanh
//                (t = 0.5 * expm1(2|u|) by a range reduction to 2^i and a degree-6 polynomial, then t / (t + 1) with
//                a refined reciprocal; tanh(u) = u for |u| < 2^-12, 1 for |2u / ln 2| >= 60.5), then
//                0.5x * tanh(u) + 0.5x. Its init loads the tanh's three programmable constants, as 1.0's
//                tanh_init<false, true> does.
//   16-bit Dest  1.0's fitted BF16 kernel: the same function as x / (1 + exp(-2u)), exp by the exponent ALU and a
//                cubic in the fraction, one Newton step on the reciprocal, rounded to bf16 nearest-even. No
//                programmable constants.
// Forms: Exact; Fast on a 32-bit Dest (spec experiment, B1 bound only, not bit-exact with any 1.0 form): the
// 16-bit Dest kernel's function without its bf16 rounding. Regions: All, LeftFaces. Not ported: 1.0's fast = true
// form (calculate_gelu_tanh_fast): no traced kernel uses it.

#include "llk_lib/vec/common.h"

namespace llk::llk_lib
{

namespace gelu_tanh_detail
{

inline constexpr float sqrt_2_over_pi = 0.7978845608028654f;
inline constexpr float k              = 0.044715f;

// The accurate FP32 tanh's programmable constants (1.0's tanh_init<false, true>).
inline constexpr float two_log2e = 2.0f * 1.442695f;     // vConstFloatPrgm0
inline constexpr float neg_ln2   = -0.6931471805599453f; // vConstFloatPrgm1
inline constexpr float expm1_c1  = 1.666667163e-1f;      // vConstFloatPrgm2

#if LLK2_SFPU_THREAD
// tanh(x) in FP32: t = 0.5 * expm1(|2x|), sign(x) * t / (t + 1). 1.0's _sfpu_tanh_fp32_accurate_, the same
// operations in the same order; reads vConstFloatPrgm0..2 (init).
sfpi_inline sfpi::vFloat tanh_fp32(const sfpi::vFloat x)
{
    // j = x * 2 log2(e); i = round(|j|) clamped to [0, 255]; f = |2x| - i ln 2.
    sfpi::vFloat j = x * sfpi::vConstFloatPrgm0;
    sfpi::vFloat a = x + x;
    sfpi::vMag m   = sfpi::convert<sfpi::vUInt8>(j, sfpi::RoundMode::Nearest);
    sfpi::vInt i   = m;
    j              = sfpi::convert<sfpi::vFloat>(m, sfpi::RoundMode::Nearest);

    a              = sfpi::setsgn(a, 0);
    sfpi::vFloat f = j * sfpi::vConstFloatPrgm1 + a;

    // expm1(f) / 2 as f + f^2 * (0.5 + f * r(f)).
    sfpi::vFloat r = 1.974105835e-04f;
    r              = r * f + 1.393318176e-3f;
    r              = r * f + 8.331298828e-3f;
    r              = r * f + 4.166680202e-2f;
    sfpi::vFloat s = f * f;
    r              = r * f + sfpi::vConstFloatPrgm2;
    sfpi::vFloat w = 0.5f;
    r              = __builtin_rvtt_sfpmad(r.get(), f.get(), w.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

    sfpi::vInt e       = i + 126;
    r                  = r * s + f;
    sfpi::vFloat scale = sfpi::setexp(sfpi::vFloat(0.0f), e);
    sfpi::vFloat bias0 = scale - w;

    // a - 1 ulp: finite for +-inf, inf or NaN for NaN, so y = 1 for every non-NaN x and NaN for NaN.
    a               = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) - 1);
    sfpi::vFloat x0 = r * scale + bias0; // t
    sfpi::vFloat y  = a * 0.0f + 1.0f;
    sfpi::vFloat x1 = x0 + 1.0f; // t + 1

    // i >= 61: the ratio is 1 within half an ulp; keep y. Else x0 / x1 by a refined reciprocal, or x for |x| < 2^-12.
    v_if (i < 61)
    {
        sfpi::vFloat rcp = sfpi::approx_recip(x1);
        sfpi::vFloat t   = -x1 * rcp + 1.0f;
        y                = x;
        rcp              = rcp * t + rcp;
        sfpi::vFloat y0  = x0 * rcp;
        sfpi::vInt x_exp = sfpi::exexp(x, sfpi::ExponentMode::Biased);
        t                = -x1 * y0 + x0;
        v_if (x_exp >= 115)
        {
            y = t * rcp + y0;
        }
        v_endif;
    }
    v_endif;

    return sfpi::copysgn(y, x);
}

// 1 / a for a positive normal a: SFPARECIP's estimate and one Newton step (1.0's _gelu_tanh_reciprocal_).
sfpi_inline sfpi::vFloat reciprocal_bf16(const sfpi::vFloat a)
{
    sfpi::vFloat y = sfpi::approx_recip(a);
    sfpi::vFloat t = a * y - 2.0f;
    return y * -t - 0.0f;
}
#endif

} // namespace gelu_tanh_detail

template <>
struct vec_function<VecFunction::GeluTanh>
{
    template <vec_params P>
    static void init()
    {
#if LLK2_SFPU_THREAD
        if constexpr (P.dest_fp32 && P.form == VecForm::Exact)
        {
            sfpi::vConstFloatPrgm0 = gelu_tanh_detail::two_log2e;
            sfpi::vConstFloatPrgm1 = gelu_tanh_detail::neg_ln2;
            sfpi::vConstFloatPrgm2 = gelu_tanh_detail::expm1_c1;
        }
#endif
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop loop)
    {
        if constexpr (P.dest_fp32 && P.form == VecForm::Polynomial)
        {
            // Polynomial (spec experiment, B1 bound only): x tanh(u) is even in x and smooth in s = x^2, so for
            // |x| <= 3.5 gelu = 0.5 x + s q(s) with q of degree 5 (least squares, halves folded in; max error
            // 6.2e-4 vs the tanh form), and max(x, 0) beyond (error there < 6.2e-4 as well). No programmable
            // constants; about half the SFPU instructions of the Fast form.
            loop(
                []() __attribute__((always_inline))
                {
                    const sfpi::vFloat x  = sfpi::dst_reg[0];
                    const sfpi::vFloat x2 = x * x;
                    const sfpi::vFloat s  = sfpi::min(x2, 12.25f);
                    sfpi::vFloat q        = -8.354580245395482e-07f;
                    q                     = q * s + 3.913359978469089e-05f;
                    q                     = q * s + -0.0007774890400469303f;
                    q                     = q * s + 0.008781657554209232f;
                    q                     = q * s + -0.06487612426280975f;
                    q                     = q * s + 0.398158460855484f;
                    sfpi::vFloat out      = q * s + 0.5f * x;
                    v_if (x2 > 12.25f)
                    {
                        out = sfpi::max(x, 0.0f);
                    }
                    v_endif;
                    sfpi::dst_reg[0] = out;
                });
        }
        else if constexpr (P.dest_fp32 && P.form == VecForm::Fast)
        {
            // Fast (spec experiment, B1 ops only): the 16-bit Dest kernel's function on FP32 Dest, x / (1 + e^-2u)
            // with e^-2u by the exponent ALU and a cubic, one Newton step on the reciprocal; no bf16 rounding here
            // (the packer narrows). About half the SFPU instructions of the FP32 tanh form.
            loop(
                []() __attribute__((always_inline))
                {
                    const sfpi::vFloat x   = sfpi::dst_reg[0];
                    const sfpi::vFloat ax  = sfpi::setsgn(x, 0);
                    const sfpi::vFloat g   = (x * x) * -0.10294324159622192f + -2.302208185195923f;
                    const sfpi::vFloat w_c = ax * g + 127.0f;
                    const sfpi::vFloat w_z = sfpi::max(w_c, 0.5f);
                    const sfpi::vInt w_m   = sfpi::exman(w_z, sfpi::MantissaMode::ImplicitOne);
                    const sfpi::vInt w_s   = sfpi::shft(w_m, sfpi::exexp(w_z), sfpi::ShiftMode::Logical);
                    const sfpi::vFloat w_y = sfpi::as<sfpi::vFloat>(w_s);
                    const sfpi::vMag w_q   = sfpi::exman(w_y);
                    const sfpi::vFloat w_f = sfpi::convert<sfpi::vFloat>(w_q, sfpi::RoundMode::Nearest);
                    sfpi::vFloat w         = 1.305414094153441e-22f;
                    w                      = w * w_f + 3.235038207097512e-15f;
                    w                      = w * w_f + 8.286510677635306e-08f;
                    w                      = w * w_f + 1.0f;
                    w                      = sfpi::setexp(w, sfpi::exexp(w_y, sfpi::ExponentMode::Biased));
                    sfpi::vFloat n         = x;
                    v_if (x < 0.0f)
                    {
                        n = n * w;
                    }
                    v_endif;
                    const sfpi::vFloat den  = w + 1.0f;
                    const sfpi::vFloat zero = 0.0f;
                    sfpi::dst_reg[0]        = n * gelu_tanh_detail::reciprocal_bf16(den) + zero;
                });
        }
        else if constexpr (P.dest_fp32)
        {
            loop(
                []() __attribute__((always_inline))
                {
                    sfpi::vFloat x            = sfpi::dst_reg[0];
                    sfpi::vFloat p            = gelu_tanh_detail::k * (x * x) + 1.0f;
                    sfpi::vFloat u            = gelu_tanh_detail::sqrt_2_over_pi * (x * p);
                    sfpi::vFloat t            = gelu_tanh_detail::tanh_fp32(u);
                    x                         = sfpi::dst_reg[0]; // re-read rather than keep x live through the tanh (as 1.0)
                    const sfpi::vFloat half_x = 0.5f * x;
                    sfpi::dst_reg[0]          = half_x * t + half_x;
                });
        }
        else
        {
            loop(
                []() __attribute__((always_inline))
                {
                    const sfpi::vFloat x  = sfpi::dst_reg[0];
                    const sfpi::vFloat ax = sfpi::setsgn(x, 0);
                    // g * |x| = -2u log2(e) for x >= 0; w_c = 127 + that, the biased exponent of exp(-2|u|), held
                    // at 0.5 or more so it underflows to 0.
                    const sfpi::vFloat g   = (x * x) * -0.10294324159622192f + -2.302208185195923f;
                    const sfpi::vFloat w_c = ax * g + 127.0f;
                    const sfpi::vFloat w_z = sfpi::max(w_c, 0.5f);
                    const sfpi::vInt w_m   = sfpi::exman(w_z, sfpi::MantissaMode::ImplicitOne);
                    const sfpi::vInt w_s   = sfpi::shft(w_m, sfpi::exexp(w_z), sfpi::ShiftMode::Logical);
                    const sfpi::vFloat w_y = sfpi::as<sfpi::vFloat>(w_s);
                    const sfpi::vMag w_q   = sfpi::exman(w_y);
                    const sfpi::vFloat w_f = sfpi::convert<sfpi::vFloat>(w_q, sfpi::RoundMode::Nearest);
                    // 2^fraction as a cubic in the raw fraction bits, then the integer part as the exponent.
                    sfpi::vFloat w = 1.305414094153441e-22f;
                    w              = w * w_f + 3.235038207097512e-15f;
                    w              = w * w_f + 8.286510677635306e-08f;
                    w              = w * w_f + 1.0f;
                    w              = sfpi::setexp(w, sfpi::exexp(w_y, sfpi::ExponentMode::Biased));
                    // x >= 0: x / (1 + e^-2u); x < 0: x e^2u / (1 + e^2u). The + 0 carries a NaN input through.
                    sfpi::vFloat n = x;
                    v_if (x < 0.0f)
                    {
                        n = n * w;
                    }
                    v_endif;
                    const sfpi::vFloat den  = w + 1.0f;
                    const sfpi::vFloat zero = 0.0f;
                    sfpi::vFloat out        = n * gelu_tanh_detail::reciprocal_bf16(den) + zero;
                    out                     = sfpi::convert<sfpi::vFloat16b>(out, sfpi::RoundMode::Nearest);
                    sfpi::dst_reg[0]        = out;
                });
        }
    }
#endif
};

} // namespace llk::llk_lib
