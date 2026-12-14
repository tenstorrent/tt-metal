// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: log (llk_lib/vec/common.h has the shape of a function file).
// y = ln(x), written from requirements for LLK 2.0 (llk-regen unit u01-log); no LLK 1.0 code.
//
// The algorithm. ISA pages are tt-isa-documentation's (TensixTile/TensixCoprocessor/ unless named otherwise).
//
//   Range reduction, in integer arithmetic on x's bits (SFPIADD, SFPSHFT with SFPSHFT_MOD1_ARITHMETIC, Blackhole):
//     t = bits(x) - bits(sqrt(2) / 2)          q = t >> 23 (arithmetic)          m = bits(x) - (q << 23)
//   so x = 2^q m with m in [sqrt(2) / 2, sqrt(2)) for every positive normal x, with no branch and no exponent
//   compare: t's exponent field is x's less one exactly when x's mantissa is below sqrt(2)'s. With f = m - 1 (exact:
//   m and 1 are within a factor of two) in [-0.2929, 0.4142] the two terms of ln(x) = q ln2 + ln(1 + f) never cancel.
//   q, a two's complement integer in [-126, 128], becomes a float through SFPCAST (BlackholeA0/.../SFPCAST_IntFloat.md,
//   from sign-magnitude: sfpi converts first) - exact.
//
//   ln(1 + f) = f + f^2 Q(f), Q(f) = (ln(1 + f) - f) / f^2, a polynomial in f by Horner's rule; then
//   y = q ln2 + r, one SFPMAD. Written so that f, the result's leading part, is added once at the end in full: the
//   rounding errors of Q (and of the coefficients) are scaled by f^2 <= 0.17, below f.
//
//   Q's coefficients: a minimax fit of Q's relative error on [sqrt(2) / 2 - 1, sqrt(2) - 1] (Lawson's iteration on
//   3000 Chebyshev nodes against mpmath), refit after rounding each high coefficient to fp16 (from the top down), so
//   that those are one SFPLOADI each (SFPLOADI_MOD0_FLOATA, SFPLOADI.md); only the low ones are FP32. Then checked in
//   a bit-exact model of the SFPU's MAD (VectorUnitMAD.md: the product cut to 27 bits and a sticky bit, one rounding
//   to nearest even), the whole body as it is written here, against fp64 log:
//     32-bit Dest, Exact (degree 8; c0..c3 FP32, c4..c8 fp16): <= 1 FP32 ULP over 2.5M random normal x and over the
//       ULP sweep's 32512 positive FP32 samples (mean 0.047); after the packer's bf16 rounding, 0 bf16 ULP on the sweep.
//     16-bit Dest (degree 2, fp16 coefficients), rounded to bf16 to nearest before the (truncating) 16-bit
//       store: <= 1 bf16 ULP over every positive normal bf16 x, 19 of 32512 off by one.
//     Fast on a 32-bit Dest (degree 3, fp16 coefficients): relative error <= 1.3e-4.
//   The design scripts: llk2/tests/tools/log_design/.
//
// Special values (IEEE 754 / PyTorch), after the polynomial:
//   x < 0, -inf, -NaN -> NaN;  +-0 -> -inf;  +inf -> +inf;  NaN -> NaN;  ln(1) = +0 exactly (q = 0, f = 0: every
//   product is a zero and the MAD's zero sum is +0, VectorUnitMAD.md).
//   Subnormal x (exponent field 0) -> -inf, of either sign. A subnormal reaches the SFPU: SFPLOAD's FP32 mode copies
//   Dst's bits (SFPLOAD.md, DstDecodeFP32), and an unpack to Dst keeps them; but the SFPU's arithmetic reads them as
//   zero (SFPMAD.md, "Denormal inputs are treated as if they were zero"), so log treats them as the zero the hardware
//   sees: -inf, as ttnn's log test of a subnormal expects (test_unary_log_subnormal_fast_mode). Through a 16-bit Dest
//   the unpacker flushes them first. PyTorch's log of an FP32 subnormal is finite (log(1e-40) = -92.1); this is the
//   one input class that differs from it.
//   The specials are two lane-masked writes over the result. First the lanes with x < 0 (SFPLE against 0 in the
//   SFPU's total order, BlackholeA0/.../SFPGT.md: every negative, -0, -inf and -NaN) or exponent field 255 (inf, NaN):
//   y = x inf + inf, so a negative finite x is -inf + inf = NaN, -inf and NaN are NaN, +inf is +inf (SFPMAD.md: inf and
//   NaN follow IEEE; a NaN is 0x7fc00000). Then the lanes with exponent field 0 (+-0, subnormals; their NaN from the
//   first write included): y = -inf.
//   Through a bf16 output a NaN reads +inf: the packer's rounding to an 8-bit exponent makes it so
//   (Packers/FormatConversion.md, "Rounding"), as for every SFPU function.
//
// One body per Dest mode and form (Fast: ttnn's fast_and_approximate_mode):
//   32-bit Dest, Exact     degree 8, FP32 accurate (the 32-bit Dest's ULP budget is 1 FP32 ULP)
//   32-bit Dest, Fast      degree 3
//   16-bit Dest, either    degree 2, rounded to bf16 (to nearest, ties away: SFPSTOCHRND) for the truncating 16-bit store
//                          (SFPSTORE.md: "when converting to FP16 / BF16, mantissa will be truncated towards zero")

#pragma once

#include <cstdint>
#include <limits>

#include "llk_lib/vec/common.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// bits(sqrt(2) / 2): the reduction's split point. In Prgm0.
inline constexpr std::int32_t vec_log_split_bits = 0x3f3504f3;
/// ln(2) rounded to FP32 (0x3f317218). In Prgm1.
inline constexpr float vec_log_ln2 = 0.693147182f;

// Q's coefficients, Q(f) = c0 + c1 f + ... . The degree-8 FP32 set: c0..c3 FP32, c4..c8 exact in fp16.
inline constexpr float vec_log_q8_c0 = -0.49999994f;   // 0xbefffffe, in Prgm2
inline constexpr float vec_log_q8_c1 = 0.33333385f;    // 0x3eaaaabc
inline constexpr float vec_log_q8_c2 = -0.250009209f;  // 0xbe800135
inline constexpr float vec_log_q8_c3 = 0.20000726f;    // 0x3e4cceb4
inline constexpr float vec_log_q8_c4 = -0.166259766f;  // fp16
inline constexpr float vec_log_q8_c5 = 0.141967773f;   // fp16
inline constexpr float vec_log_q8_c6 = -0.131103516f;  // fp16
inline constexpr float vec_log_q8_c7 = 0.127807617f;   // fp16
inline constexpr float vec_log_q8_c8 = -0.0777587891f; // fp16

// The degree-3 set (Fast on a 32-bit Dest), all exact in fp16.
inline constexpr float vec_log_q3_c0 = -0.499755859375f;
inline constexpr float vec_log_q3_c1 = 0.335205078125f;
inline constexpr float vec_log_q3_c2 = -0.267333984375f;
inline constexpr float vec_log_q3_c3 = 0.18017578125f;

// The degree-2 set (a 16-bit Dest), all exact in fp16.
inline constexpr float vec_log_q2_c0 = -0.5009765625f;
inline constexpr float vec_log_q2_c1 = 0.349609375f;
inline constexpr float vec_log_q2_c2 = -0.2318115234375f;

/// Q's polynomial degree for a form and a Dest mode (see the file comment).
template <bool Fast, bool Fp32>
inline constexpr int vec_log_degree = !Fp32 ? 2 : Fast ? 3 : 8;

/// Q(f) by Horner's rule. The degree-8 set's FP32 coefficients are c0 in Prgm2 and c1..c3 as the caller holds them
/// (LRegs loaded before the loop, llk_lib/vec/common.h "Hoisted constants"); the fp16 ones are one SFPLOADI each.
template <int Degree, typename C1, typename C2, typename C3>
sfpi_inline sfpi::vFloat vec_log_q(const sfpi::vFloat f, C1 c1, C2 c2, C3 c3)
{
    if constexpr (Degree == 8)
    {
        return vec_polynomial::eval(
            f,
            sfpi::vConstFloatPrgm2,
            c1,
            c2,
            c3,
            vec_log_q8_c4,
            vec_log_q8_c5,
            vec_log_q8_c6,
            vec_log_q8_c7,
            vec_log_q8_c8);
    }
    else if constexpr (Degree == 3)
    {
        return vec_polynomial::eval(f, vec_log_q3_c0, vec_log_q3_c1, vec_log_q3_c2, vec_log_q3_c3);
    }
    else
    {
        static_assert(Degree == 2, "log: Q of degree 2, 3 or 8");
        return vec_polynomial::eval(f, vec_log_q2_c0, vec_log_q2_c1, vec_log_q2_c2);
    }
}

/// ln(x) of one value, special values included. Needs vec_log_init's constants.
template <bool Fast, bool Fp32, typename C1, typename C2, typename C3>
sfpi_inline sfpi::vFloat vec_log_value(const sfpi::vFloat x, C1 c1, C2 c2, C3 c3)
{
    // x = 2^q m, m in [sqrt(2) / 2, sqrt(2)).
    const sfpi::vInt bits = sfpi::as<sfpi::vInt>(x);
    const sfpi::vInt t    = bits - sfpi::vConstIntPrgm0;
    const sfpi::vInt q    = sfpi::shft(t, -23, sfpi::ShiftMode::Arithmetic);
    const sfpi::vFloat m  = sfpi::as<sfpi::vFloat>(bits - (q << 23));
    const sfpi::vFloat f  = m - 1.0f;

    // ln(1 + f) = f + f^2 Q(f); y = q ln2 + ln(1 + f).
    const sfpi::vFloat qf = sfpi::convert<sfpi::vFloat>(q, sfpi::RoundMode::Nearest); // exact: |q| <= 128
    const sfpi::vFloat r  = (f * f) * vec_log_q<vec_log_degree<Fast, Fp32>>(f, c1, c2, c3) + f;
    sfpi::vFloat y        = qf * sfpi::vConstFloatPrgm1 + r;
    if constexpr (!Fp32)
    {
        y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest); // the 16-bit store truncates
    }

    // The special values (file comment).
    const sfpi::vInt exponent = sfpi::exexp(x, sfpi::ExponentMode::Biased);
    v_if (x < 0.0f || exponent >= 255)
    {
        const sfpi::vFloat infinity = std::numeric_limits<float>::infinity();
        y                           = x * infinity + infinity;
    }
    v_endif;
    v_if (exponent == 0)
    {
        y = -std::numeric_limits<float>::infinity();
    }
    v_endif;
    return y;
}

/// log's part of vec_configure: the split point (Prgm0), ln 2 (Prgm1) and, for the degree-8 Q, its c0 (Prgm2).
template <bool Fast, bool Fp32>
inline void vec_log_init()
{
    sfpi::vConstIntPrgm0   = vec_log_split_bits;
    sfpi::vConstFloatPrgm1 = vec_log_ln2;
    if constexpr (vec_log_degree<Fast, Fp32> == 8)
    {
        sfpi::vConstFloatPrgm2 = vec_log_q8_c0;
    }
}

/// ln(x) on Iterations iterations, in place.
template <bool Fast, bool Fp32, int Iterations>
inline void vec_log_iterations()
{
    constexpr bool hoist = vec_log_degree<Fast, Fp32> == 8;
    vec_hoisted_if<hoist> c1 = vec_log_q8_c1;
    vec_hoisted_if<hoist> c2 = vec_log_q8_c2;
    float c3                 = vec_log_q8_c3; // a third hoisted LReg does not fit ("too few lregs")
#pragma GCC unroll 8
    for (int d = 0; d < Iterations; d++)
    {
        sfpi::dst_reg[0] = vec_log_value<Fast, Fp32>(sfpi::dst_reg[0], c1, c2, c3);
        sfpi::dst_reg++;
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD
