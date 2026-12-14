// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: log (llk_lib/vec/common.h has the shape of a function file).
// y = ln(x), written from requirements for LLK 2.0 (llk-regen unit u01-log); no LLK 1.0 code.
//
// ISA pages are tt-isa-documentation's (TensixTile/TensixCoprocessor/ unless named otherwise). One body per Dest mode;
// the Fast form (ttnn's fast_and_approximate_mode) is the same body: LLK 1.0's approximate log is held to the same ULP
// budget as its accurate one (the Log rows of sfpu_accuracy_budget_bh.yaml carry no approximation key), so there is no
// accuracy to trade.
//
// Range reduction, in integer arithmetic on x's bits (SFPIADD, SFPSHFT):
//   t = bits(x) - bits(s)      q = t >> 23      m = bits(x) - (q << 23)
// so x = 2^q m with m in [s, 2s) for every positive normal x, without a branch: t's exponent field is x's less one
// exactly when x's mantissa is below s's. The split s is near sqrt(2) / 2, so that the two terms of
// ln(x) = q ln2 + ln(m) never cancel, and has a zero low half, so that it is one SFPLOADI (SFPLOADI.md, FLOATB).
//
// 32-bit Dest (FP32 accurate: LLK 1.0's budget is 1 FP32 ULP). s = 0x3f350000 (0.70703125).
//   f = m - 1 (exact), ln(m) = f + f^2 Q(f), Q of degree 7 by Horner's rule; y = q ln2 + ln(m), one SFPMAD.
//   q, two's complement, becomes a float through SFPCAST (BlackholeA0/.../SFPCAST_IntInt.md then SFPCAST_IntFloat.md:
//   sign-magnitude in) - exact. f, the result's leading part, is added once at the end in full, so the rounding errors
//   of Q and of its coefficients are scaled by f^2 <= 0.18.
//   Q's coefficients: minimax on Q's relative error over [s - 1, 2s - 1] (Lawson's iteration against mpmath), refit
//   after rounding each high coefficient to fp16 from the top down (c3..c7: one SFPLOADI each, FLOATA); c0..c2 FP32,
//   kept in registers. Checked in a bit-exact model of the SFPU's MAD (VectorUnitMAD.md) against fp64 log: <= 1 FP32
//   ULP on the ULP sweep's FP32 samples and on every positive normal bf16 and fp16 x, after nudging c0 and c2 by a few
//   ULP (2 ULP on some random FP32 x off the sweep).
//
// 16-bit Dest (bf16; LLK 1.0's budget is 1 bf16 ULP). s = 0x3f320000 (0.6953125). The result is truncated by the 16-bit
// store (SFPSTORE.md: "when converting to FP16 / BF16, mantissa will be truncated towards zero"), and a truncated value
// is within one bf16 step of the correctly rounded one whenever the approximation errs by less than half a step low or
// a whole step high: a cubic suffices, fit to that window, with no rounding instruction.
//   q is biased by 256 for free: t = bits(x) - (bits(s) + 2^31) (mod 2^32), shifted logically, is q + 256 >= 0, one
//   SFPCAST (sign-magnitude); and bits(x) - ((q + 256) << 23) wraps the 2^31 into the sign bit: it is -m exactly.
//   ln(m) = P(-m), a cubic by Horner's rule, whose last addend is w = (q + 256) ln2 + A0 with A0 = a0 - 256 ln2:
//   256 ln2 is exact in FP32 (a power of two times ln2), the product is cut to 27 bits (VectorUnitMAD.md), an error
//   below 2^-19 against a bf16 step of at least 2^-9 there. A0 is chosen so that ln(1) evaluates to +0 exactly.
//   The cubic: the f-form f + f^2 (c0 + c1 f), c0 = -0.519, c1 = 0.328 (split and coefficients searched together in
//   the bit-exact model), expanded in -m. <= 1 bf16 ULP over every positive normal bf16 x after the truncating store.
//
// Special values (IEEE 754 / PyTorch), over the result:
//   x < 0 (-0 apart), -inf, NaN -> NaN;  +-0 -> -inf;  +inf -> +inf;  ln(1) = +0 exactly (the polynomial's zero).
//   Subnormal x -> -inf, of either sign. SFPLOAD hands a subnormal in Dest over as its bits (SFPLOAD.md; ttsim shows
//   one arriving through a 16-bit Dest too, so both widths test for it), and the SFPU's arithmetic reads it as zero
//   (VectorUnitMAD.md: "Denormal inputs are zero"), so log treats it as the zero the hardware sees: -inf, as ttnn's log
//   test of a subnormal expects (test_unary_log_subnormal_fast_mode). PyTorch's log of an FP32 subnormal is finite
//   (log(1e-40) = -92.1); this is the one input class that differs from it.
//   The lanes outside (lo, +inf), lo the largest positive subnormal (BlackholeA0/.../SFPGT.md: the total order
//   -NaN < -inf < ... < -0 < +0 < ... < +inf < +NaN, so x <= lo holds for -0 and -NaN, and +NaN is above +inf), take
//   y = x inf + inf: -inf + inf = NaN for a negative, NaN for a NaN or -inf, +inf for +inf (VectorUnitMAD.md: a NaN is
//   0x7fc00000). Among them, the lanes with exponent field 0 (+-0, the subnormals; SFPEXEXP.md) take y = -inf.
//   Through a bf16 output a NaN reads +inf: the packer's rounding to an 8-bit exponent makes it so
//   (Packers/FormatConversion.md, "Rounding"), as for every SFPU function.
//   The design scripts: llk2/tests/tools/log_design/.

#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>

#include "llk_lib/vec/common.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// ln(2) rounded to FP32 (0x3f317218). In Prgm1.
inline constexpr float vec_log_ln2 = 0.693147182f;

// 32-bit Dest. Split 0x3f350000; -bits(split) = 0xc0cb0000 is the float -6.34375.
inline constexpr float vec_log32_neg_split = -6.34375f;
// Q(f) = c0 + c1 f + ... + c7 f^7: c0 (Prgm2), c1 (Prgm0), c2 (a register) FP32; c3..c7 exact in fp16. The fit
// (log_design/fit32.py), then c0 and c2 nudged by 2 and 24 ULP (log_design/tweak32.py) so the bit-exact model gives
// at most 1 FP32 ULP on every positive normal BF16 and FP16 input and on the FP32 ULP sweep.
inline constexpr float vec_log32_c0 = -0.5f;
inline constexpr float vec_log32_c1 = 0.3333381712436676f;   // 0x3eaaab4d
inline constexpr float vec_log32_c2 = -0.25001510977745056f; // 0xbe8001fb
inline constexpr float vec_log32_c3 = 0.19970703125f;
inline constexpr float vec_log32_c4 = -0.165771484375f;
inline constexpr float vec_log32_c5 = 0.148193359375f;
inline constexpr float vec_log32_c6 = -0.1422119140625f;
inline constexpr float vec_log32_c7 = 0.089111328125f;

// 16-bit Dest. Split 0x3f320000; -(bits(split) + 2^31) mod 2^32 = 0x40ce0000 is the float 6.4375.
inline constexpr float vec_log16_neg_split = 6.4375f;
// ln(m) = ((b3 m' + b2) m' + b1) m' + a0 with m' = -m; b1 in Prgm0, A0 = a0 - 256 ln2 in Prgm2, b2 and b3 in registers.
inline constexpr float vec_log16_b3 = -0.328000009059906f;   // 0xbea7ef9e
inline constexpr float vec_log16_b2 = -1.503000020980835f;   // 0xbfc0624e
inline constexpr float vec_log16_b1 = -3.0220000743865967f;  // 0xc0416873
inline constexpr float vec_log16_a0 = -179.2926788330078f;   // 0xc3334aed

/// y = a b + c on the lanes inside (subnormal_max, +inf), the special values on the others (file comment): x inf + inf,
/// then -inf on those with exponent field 0 (+-0, subnormals: SFPLOAD hands a subnormal over as such from either Dest
/// width, and SFPMAD reads it as zero). The comparisons go first, so that they fill the latency of the SFPMAD that made
/// c (SFPMAD.md: two cycles on Blackhole, a dependent instruction right behind it waits one); a special lane's a b + c
/// is never needed. exponent: SFPEXEXP's biased exponent of x, or nullptr to compute it on the special lanes only
/// (fewer live LRegs).
template <typename Exponent>
sfpi_inline sfpi::vFloat vec_log_select(
    const sfpi::vFloat x,
    const sfpi::vFloat a,
    const sfpi::vFloat b,
    sfpi::vFloat y, // c
    const sfpi::vFloat subnormal_max,
    const sfpi::vFloat infinity,
    const Exponent exponent)
{
    v_if (x > subnormal_max && x < infinity)
    {
        y = a * b + y;
    }
    v_else
    {
        y = x * infinity + infinity;
        if constexpr (std::is_same_v<Exponent, std::nullptr_t>)
        {
            v_if (sfpi::exexp(x, sfpi::ExponentMode::Biased) == 0)
            {
                y = -infinity;
            }
            v_endif;
        }
        else
        {
            v_if (exponent == 0)
            {
                y = -infinity;
            }
            v_endif;
        }
    }
    v_endif;
    return y;
}

/// ln(x), 32-bit Dest. Needs vec_log_init's constants. Written in the order that fills SFPMAD's latency.
sfpi_inline sfpi::vFloat vec_log32_value(
    const sfpi::vFloat x, const sfpi::vFloat c2, const sfpi::vFloat subnormal_max, const sfpi::vFloat infinity)
{
    const sfpi::vInt bits = sfpi::as<sfpi::vInt>(x);
    sfpi::vInt t          = sfpi::as<sfpi::vInt>(sfpi::vFloat(vec_log32_neg_split));
    t += bits;
    const sfpi::vInt q   = sfpi::shft(t, -23, sfpi::ShiftMode::Arithmetic);
    const sfpi::vFloat f = sfpi::as<sfpi::vFloat>(bits - (q << 23)) - 1.0f;

    sfpi::vFloat acc      = vec_log32_c7 * f + vec_log32_c6;
    acc                   = acc * f + vec_log32_c5;
    acc                   = acc * f + vec_log32_c4;
    acc                   = acc * f + vec_log32_c3;
    const sfpi::vFloat f2 = f * f;
    acc                   = acc * f + c2;
    const sfpi::vSMag qs  = sfpi::convert<sfpi::vSMag>(q); // SFPCAST_IntInt.md
    acc                   = acc * f + sfpi::vConstFloatPrgm0;
    const sfpi::vFloat qf = sfpi::convert<sfpi::vFloat>(qs, sfpi::RoundMode::Nearest); // exact: |q| <= 129
    acc                   = acc * f + sfpi::vConstFloatPrgm2;
    const sfpi::vFloat r  = f2 * acc + f;
    return vec_log_select(x, qf, sfpi::vConstFloatPrgm1, r, subnormal_max, infinity, nullptr);
}

/// ln(x), 16-bit Dest. Needs vec_log_init's constants.
sfpi_inline sfpi::vFloat vec_log16_value(
    const sfpi::vFloat x, const sfpi::vFloat b2, const sfpi::vFloat b3, const sfpi::vFloat subnormal_max, const sfpi::vFloat infinity)
{
    const sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(x);
    sfpi::vUInt t          = sfpi::as<sfpi::vUInt>(sfpi::vFloat(vec_log16_neg_split));
    t += bits;
    const sfpi::vUInt q   = sfpi::shft(t, -23); // q + 256: logical
    const sfpi::vFloat mn = sfpi::as<sfpi::vFloat>(bits - (q << 23)); // -m

    const sfpi::vFloat qf = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(q), sfpi::RoundMode::Nearest); // exact
    sfpi::vFloat p        = b3 * mn + b2;
    const sfpi::vFloat w  = qf * sfpi::vConstFloatPrgm1 + sfpi::vConstFloatPrgm2;
    p                     = p * mn + sfpi::vConstFloatPrgm0;
    return vec_log_select(x, p, mn, w, subnormal_max, infinity, nullptr);
}

/// log's part of vec_configure: ln 2 (Prgm1) and the Dest mode's polynomial constants (Prgm0, Prgm2).
template <bool Fast, bool Fp32>
inline void vec_log_init()
{
    sfpi::vConstFloatPrgm1 = vec_log_ln2;
    if constexpr (Fp32)
    {
        sfpi::vConstFloatPrgm0 = vec_log32_c1;
        sfpi::vConstFloatPrgm2 = vec_log32_c0;
    }
    else
    {
        sfpi::vConstFloatPrgm0 = vec_log16_b1;
        sfpi::vConstFloatPrgm2 = vec_log16_a0;
    }
}

/// ln(x) on Iterations iterations, in place. Fast is Exact (file comment).
template <bool Fast, bool Fp32, int Iterations>
inline void vec_log_iterations()
{
    const sfpi::vFloat infinity      = std::numeric_limits<float>::infinity();
    const sfpi::vFloat subnormal_max = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x007fffff));
    if constexpr (Fp32)
    {
        const sfpi::vFloat c2 = vec_log32_c2;
#pragma GCC unroll 8
        for (int d = 0; d < Iterations; d++)
        {
            sfpi::dst_reg[0] = vec_log32_value(sfpi::dst_reg[0], c2, subnormal_max, infinity);
            sfpi::dst_reg++;
        }
    }
    else
    {
        const sfpi::vFloat b2 = vec_log16_b2;
        const sfpi::vFloat b3 = vec_log16_b3;
#pragma GCC unroll 8
        for (int d = 0; d < Iterations; d++)
        {
            sfpi::dst_reg[0] = vec_log16_value(sfpi::dst_reg[0], b2, b3, subnormal_max, infinity);
            sfpi::dst_reg++;
        }
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD
