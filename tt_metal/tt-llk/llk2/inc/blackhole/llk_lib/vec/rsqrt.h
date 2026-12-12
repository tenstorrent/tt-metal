// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_rsqrt: 1 / sqrt(x), the norms' inverse deviation. The arithmetic is 1.0's (calculate_rsqrt with RsqrtMode
// Default, after Kokosinski et al., "Fast and accurate approximation algorithms for computing floating point square
// root", Numerical Algorithms 2024): a magic-constant seed y0 = K - (bits(x) >> 1), then
//   Exact (1.0 APPROX = false, SQRT_23-bits): one polynomial step y1 = y0 * (k1 + c * (k2 + c)), c = -y0 * x * y0,
//         then one Newton step y = y1 + (1 - x * y1 * y1) * y1 / 2;
//   Fast  (1.0 APPROX = true, SQRT_10-bits): one step y = y0 * (k1 - y0 * x * y0).
// Edges, both forms: +-0 gives +-inf, +inf gives 0, a negative gives NaN (inf once a 16-bit Dest keeps bf16);
// computed as 1.0 does (inf's bits minus x's bits for the first two), so every bit agrees.
// With a 16-bit Dest the result is rounded to bf16, nearest even, before the store (1.0's convert to vFloat16b).
// The constants live in the SFPU's programmable constant registers, written by init on every call.
// Forms: Exact, Fast. Regions: All, LeftFaces. Not ported: 1.0's RsqrtMode::Fast (no negative check; untraced).

#include <cstdint>

#include "llk_lib/vec/common.h"

namespace llk::llk_lib
{

namespace rsqrt_detail
{

// The seed constant K and the step coefficients k1, k2 of each form (1.0's sqrt_init).
inline constexpr std::uint32_t exact_seed = 0x5f1110a0;
inline constexpr float exact_k1           = 2.2825186f;
inline constexpr float exact_k2           = 2.2533049f;
inline constexpr std::uint32_t fast_seed  = 0x5f0b3892;
inline constexpr float fast_k1            = 1.89099014875f;

#if LLK2_SFPU_THREAD
template <bool Fast>
sfpi_inline sfpi::vFloat rsqrt(const sfpi::vFloat x)
{
    // Seed: K - (bits(x) >> 1), as an integer, read as a float.
    const sfpi::vInt half_bits = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
    sfpi::vFloat y             = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - half_bits);

    const sfpi::vInt inf_bits = sfpi::as<sfpi::vInt>(sfpi::vFloat(sfpi::sFloat16b(__builtin_inff())));
    // The last step, y + t * d (Exact: y + (1 - x y^2) * y / 2) or y * t (Fast), is taken only where x is finite and
    // not zero, as 1.0 takes it.
    sfpi::vFloat t;
    sfpi::vFloat d;
    if constexpr (Fast)
    {
        const sfpi::vFloat xy    = x * y;
        const sfpi::vFloat neg_y = -y;
        t                        = sfpi::vConstFloatPrgm1 + neg_y * xy;
    }
    else
    {
        sfpi::vFloat xy      = x * y;
        sfpi::vFloat neg_y   = -y;
        const sfpi::vFloat c = neg_y * xy;
        y                    = y * (sfpi::vConstFloatPrgm1 + c * (sfpi::vConstFloatPrgm2 + c));
        xy                   = x * y;
        neg_y                = -y;
        t                    = 1.0f + (neg_y * xy); // 1 - x y^2
        d                    = sfpi::addexp(y, -1); // y / 2
    }

    // inf - x as integers: 0 for x = +inf; inf's bits for +0 and, carrying x's sign, -inf's for -0.
    const sfpi::vInt inf_minus_x = inf_bits - sfpi::as<sfpi::vInt>(x);
    // x << 1 drops the sign: zero for +-0 only.
    const sfpi::vInt magnitude = sfpi::as<sfpi::vInt>(x) << 1;
    v_if (inf_minus_x != 0 && magnitude != 0)
    {
        if constexpr (Fast)
        {
            y = y * t;
        }
        else
        {
            y = t * d + y;
        }
        v_if (x < 0.0f)
        {
            y = __builtin_nanf("");
        }
        v_endif;
    }
    v_else
    {
        y = sfpi::as<sfpi::vFloat>(inf_minus_x);
    }
    v_endif;
    return y;
}
#endif

} // namespace rsqrt_detail

template <>
struct vec_function<VecFunction::Rsqrt>
{
    template <vec_params P>
    static void init()
    {
#if LLK2_SFPU_THREAD
        if constexpr (P.form == VecForm::Fast)
        {
            sfpi::vConstIntPrgm0   = rsqrt_detail::fast_seed;
            sfpi::vConstFloatPrgm1 = rsqrt_detail::fast_k1;
        }
        else
        {
            sfpi::vConstIntPrgm0   = rsqrt_detail::exact_seed;
            sfpi::vConstFloatPrgm1 = rsqrt_detail::exact_k1;
            sfpi::vConstFloatPrgm2 = rsqrt_detail::exact_k2;
        }
#endif
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop loop)
    {
        constexpr bool fast = P.form == VecForm::Fast;
        loop(
            []() __attribute__((always_inline))
            {
                sfpi::vFloat y = rsqrt_detail::rsqrt<fast>(sfpi::dst_reg[0]);
                if constexpr (!P.dest_fp32)
                {
                    y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
                }
                sfpi::dst_reg[0] = y;
            });
    }
#endif
};

} // namespace llk::llk_lib
