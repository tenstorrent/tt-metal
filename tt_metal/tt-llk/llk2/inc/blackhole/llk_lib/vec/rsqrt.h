// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: rsqrt (llk_lib/vec/common.h has the shape of a function file).
// 1 / sqrt(x). Moved from tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_rsqrt.h and
// ckernel_sfpu_sqrt.h: _calculate_sqrt_body_<APPROXIMATE = false, RECIPROCAL = true, FAST_APPROX = false> and
// sqrt_init<false>, expression for expression (1.0's rsqrt_tile<RsqrtMode::Default>). Fast is 1.0's approximate form,
// _calculate_sqrt_body_<APPROXIMATE = true, RECIPROCAL = true, FAST_APPROX = false> and sqrt_init<true>: what
// rsqrt_tile<RsqrtMode::Default> runs in a kernel built with APPROX (layernorm). 1.0's FAST_APPROX (RsqrtMode::Fast,
// no edge guards) is not ported.
//
// See: Kokosinski, Z., Gepner, P., Moroz, L. et al. Fast and accurate approximation algorithms for computing floating
// point square root. Numerical Algorithms (2024). https://doi.org/10.1007/s11075-024-01932-7
// Algorithm SQRT_23-bits with the reciprocal modification: y0 = as_float(0x5f1110a0 - (bits(x) >> 1)),
// c = -y0 (x y0), y = y0 (2.2825186 + c (2.2533049 + c)), then one correction y += (1 - x y y) (y / 2).
// Edges: x = +-0 -> +-inf, x = +inf -> 0, x < 0 -> NaN, NaN propagates.

#pragma once

#include <cstdint>
#include <limits>

#include "llk_lib/vec/common.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// The constants of the SQRT_23-bits algorithm (1.0's sqrt_init<false>): the magic number in Prgm0, the two
/// polynomial coefficients in Prgm1 and Prgm2.
inline constexpr std::int32_t vec_rsqrt_magic = 0x5f1110a0;
inline constexpr float vec_rsqrt_k1           = 2.2825186f;
inline constexpr float vec_rsqrt_k2           = 2.2533049f;

/// x's bits with the sign shifted out: `!= 0` is a magnitude test that treats -0.0 and +0.0 alike.
sfpi_inline sfpi::vInt vec_rsqrt_bits_without_sign(const sfpi::vFloat x)
{
    return sfpi::as<sfpi::vInt>(x) << 1;
}

/// 1 / sqrt(x) of one value (1.0's _calculate_sqrt_body_<false, true, false>). Needs vec_rsqrt_init's constants.
sfpi_inline sfpi::vFloat vec_rsqrt_value(const sfpi::vFloat x)
{
    sfpi::vInt i   = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i);

    sfpi::vFloat xy          = x * y;
    sfpi::vFloat negative_y  = -y;
    sfpi::vFloat c           = negative_y * xy;
    sfpi::vFloat infinity    = sfpi::sFloat16b(std::numeric_limits<float>::infinity());
    sfpi::vInt infinity_bits = sfpi::as<sfpi::vInt>(infinity);
    y                        = y * (sfpi::vConstFloatPrgm1 + c * (sfpi::vConstFloatPrgm2 + c));
    xy                       = x * y;
    negative_y               = -y;
    sfpi::vFloat one_minus_xyy = 1.0f + (negative_y * xy);

    sfpi::vFloat half_y              = sfpi::addexp(y, -1);
    sfpi::vInt x_bits                = sfpi::as<sfpi::vInt>(x);
    sfpi::vInt infinity_minus_x_bits = infinity_bits - x_bits;
    // If x != inf and x has a non-zero magnitude.
    v_if (infinity_minus_x_bits != 0 && vec_rsqrt_bits_without_sign(x) != 0)
    {
        y = one_minus_xyy * half_y + y;
        // This region already excludes +/-0 and +inf, so a bare sign test is enough.
        v_if (x < 0.0f)
        {
            y = std::numeric_limits<float>::quiet_NaN(); // nan for fp32, inf for bf16
        }
        v_endif;
    }
    // Otherwise x = +/-0 gives +/-inf (the subtraction carries x's sign), x = inf gives 0.
    v_else
    {
        y = sfpi::as<sfpi::vFloat>(infinity_minus_x_bits);
    }
    v_endif;
    return y;
}

/// The constants of the approximate form, SQRT_10-bits (1.0's sqrt_init<true>): the magic number in Prgm0, the one
/// coefficient in Prgm1.
inline constexpr std::int32_t vec_rsqrt_fast_magic = 0x5f0b3892;
inline constexpr float vec_rsqrt_fast_k1           = 1.89099014875f;

/// 1 / sqrt(x) of one value, the approximate form (1.0's _calculate_sqrt_body_<true, true, false>): y0 from the magic
/// number, one step y = y0 (k1 - y0 (x y0)). Needs vec_rsqrt_init<true, ...>'s constants.
sfpi_inline sfpi::vFloat vec_rsqrt_fast_value(const sfpi::vFloat x)
{
    sfpi::vInt i   = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i);

    sfpi::vFloat c           = x * y;
    sfpi::vFloat negative_y  = -y;
    sfpi::vFloat infinity    = sfpi::sFloat16b(std::numeric_limits<float>::infinity());
    sfpi::vInt infinity_bits = sfpi::as<sfpi::vInt>(infinity);
    sfpi::vFloat t           = sfpi::vConstFloatPrgm1 + negative_y * c;
    sfpi::vInt x_bits                = sfpi::as<sfpi::vInt>(x);
    sfpi::vInt infinity_minus_x_bits = infinity_bits - x_bits;
    // If x != inf and x has a non-zero magnitude.
    v_if (infinity_minus_x_bits != 0 && vec_rsqrt_bits_without_sign(x) != 0)
    {
        y = y * t;
        // This region already excludes +/-0 and +inf, so a bare sign test is enough.
        v_if (x < 0.0f)
        {
            y = std::numeric_limits<float>::quiet_NaN(); // nan for fp32, inf for bf16
        }
        v_endif;
    }
    // Otherwise x = +/-0 gives +/-inf (the subtraction carries x's sign), x = inf gives 0.
    v_else
    {
        y = sfpi::as<sfpi::vFloat>(infinity_minus_x_bits);
    }
    v_endif;
    return y;
}

/// rsqrt's part of vec_configure: the magic number and the coefficients (Prgm0..2; the approximate form has one
/// coefficient, Prgm1). Fp32 is not read.
template <bool Fast, bool Fp32>
inline void vec_rsqrt_init()
{
    if constexpr (Fast)
    {
        sfpi::vConstIntPrgm0   = vec_rsqrt_fast_magic;
        sfpi::vConstFloatPrgm1 = vec_rsqrt_fast_k1;
    }
    else
    {
        sfpi::vConstIntPrgm0   = vec_rsqrt_magic;
        sfpi::vConstFloatPrgm1 = vec_rsqrt_k1;
        sfpi::vConstFloatPrgm2 = vec_rsqrt_k2;
    }
}

/// 1 / sqrt(x) on Iterations iterations, in the Exact or the approximate (Fast) form. A 16-bit Dest rounds the result
/// to bf16 (nearest), as 1.0 does before its store.
template <bool Fast, bool Fp32, int Iterations>
inline void vec_rsqrt_iterations()
{
#pragma GCC unroll 8
    for (int d = 0; d < Iterations; d++)
    {
        sfpi::vFloat tmp = Fast ? vec_rsqrt_fast_value(sfpi::dst_reg[0]) : vec_rsqrt_value(sfpi::dst_reg[0]);
        if constexpr (!Fp32)
        {
            tmp = sfpi::convert<sfpi::vFloat16b>(tmp, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = tmp;
        sfpi::dst_reg++;
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD
