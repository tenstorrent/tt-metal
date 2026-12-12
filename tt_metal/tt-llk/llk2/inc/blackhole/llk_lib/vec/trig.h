// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_sin, vec_cos: sin(x) and cos(x). The arithmetic is 1.0's (calculate_sine / calculate_cosine), so every bit
// agrees with it. Both share one range reduction and one polynomial:
//   1. a quadrant index j (an integer in an FP32) and its parity:
//        sin  j = round(x / pi)                        (x * 1/pi + 1.5 * 2^23: the mantissa holds the integer)
//        cos  j = 2 round(x / pi + 1/2) - 1            (an odd multiple of pi/2: cos(x) = sin(x - j pi/2) up to sign)
//   2. a four-stage Cody-Waite reduction a = x + j P0 + j P1 + j P2 + j P3, the P's splitting -pi (sin) or -pi/2
//      (cos): P0 exact in bf16, P1 in fp16 (one SFPLOADI each), P2 and P3 in the programmable constant registers;
//      a is in [-pi/2, pi/2];
//   3. the sign from j's parity (the mantissa's last bit moved to the sign), then
//        sin(a) = a + a^3 (C0 + a^2 (C1 + a^2 (C2 + a^2 C3)))     (fp32 Dest; C3 dropped and other C's with a 16-bit Dest)
//      rounded to bf16, nearest even, before a 16-bit store.
// The constants P2, P3 and 1/pi live in the SFPU's programmable constant registers (vConstFloatPrgm0..2), written by
// init on every call (1.0 writes them once in sine_init / cosine_init). 1.0's APPROX does not change these
// functions, so they have one form. Forms: Exact. Regions: All, LeftFaces.

#include <cstdint>

#include "llk_lib/vec/common.h"

namespace llk::llk_lib
{

namespace trig_detail
{

// The Cody-Waite split of the period's half: -pi for sin, -pi/2 for cos (each P of cos is sin's halved).
struct reduction
{
    float p0; // exact in bf16
    float p1; // exact in fp16
    float p2; // vConstFloatPrgm0
    float p3; // vConstFloatPrgm1
};

inline constexpr reduction sin_reduction {-0x1.92p+1f, -0x1.fbp-11f, -0x1.51p-21f, -0x1.0b4612p-33f};
inline constexpr reduction cos_reduction {-0x1.92p+0f, -0x1.fbp-12f, -0x1.51p-22f, -0x1.0b4612p-34f};
inline constexpr float frac_1_pi     = 0.31830987334251404f; // vConstFloatPrgm2
inline constexpr float rounding_bias = 0x1.8p23f;            // 1.5 * 2^23: x + bias rounds x to an integer

// sin(a) on [0, pi/2] per Dest precision: a + a^3 (C0 + a^2 (C1 + a^2 (C2 + a^2 C3))).
inline constexpr float fp32_c3 = 0x1.5dc908p-19f;
inline constexpr float fp32_c2 = -0x1.9f70fp-13f;
inline constexpr float fp32_c1 = 0x1.110edap-7f;
inline constexpr float fp32_c0 = -0x1.55554cp-3f;
inline constexpr float bf16_c2 = -0x1.8b10a4p-13f;
inline constexpr float bf16_c1 = 0x1.10c2a2p-7f;
inline constexpr float bf16_c0 = -0x1.5554a4p-3f;

#if LLK2_SFPU_THREAD
// Step 2: a = x + j (P0 + P1 + P2 + P3), one stage at a time.
template <const reduction& R>
sfpi_inline sfpi::vFloat cody_waite(const sfpi::vFloat x, const sfpi::vFloat j)
{
    sfpi::vFloat a = x + j * R.p0;
    a              = a + j * R.p1;
    a              = a + j * sfpi::vConstFloatPrgm0;
    a              = a + j * sfpi::vConstFloatPrgm1;
    return a;
}

// The polynomial's coefficients, loaded into registers once per face (as 1.0 loads them before its loop, so every
// step is one SFPMAD on registers); c3 is unused with a 16-bit Dest.
struct coefficients
{
    sfpi::vFloat c3, c2, c1, c0;
};

template <bool DestFp32>
sfpi_inline coefficients load_coefficients()
{
    coefficients c;
    if constexpr (DestFp32)
    {
        c.c3 = fp32_c3;
        c.c2 = fp32_c2;
        c.c1 = fp32_c1;
        c.c0 = fp32_c0;
    }
    else
    {
        c.c2 = bf16_c2;
        c.c1 = bf16_c1;
        c.c0 = bf16_c0;
    }
    return c;
}

// Step 3: sin of the reduced a, its sign flipped where q (j's bits) is odd; rounded to bf16 for a 16-bit Dest.
template <bool DestFp32>
sfpi_inline sfpi::vFloat signed_sin(const coefficients& k, sfpi::vFloat a, sfpi::vInt q)
{
    q                    = q << 31;
    const sfpi::vFloat s = a * a;
    a                    = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) ^ q);
    sfpi::vFloat r;
    if constexpr (DestFp32)
    {
        r                    = k.c3 * s + k.c2;
        r                    = r * s + k.c1;
        const sfpi::vFloat c = a * s;
        r                    = r * s + k.c0;
        r                    = r * c + a;
    }
    else
    {
        r                    = k.c2 * s + k.c1;
        const sfpi::vFloat c = a * s;
        r                    = r * s + k.c0;
        r                    = r * c + a;
        r                    = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
    }
    return r;
}

// sin(x): j = round(x / pi), one SFPMAD x * (1/pi) + bias (the builtin keeps it one SFPLOADI + SFPMAD, as 1.0).
template <bool DestFp32>
sfpi_inline sfpi::vFloat sin(const coefficients& k, const sfpi::vFloat x)
{
    const sfpi::vFloat bias   = sfpi::sFloat16b(rounding_bias);
    const sfpi::vFloat inv_pi = sfpi::vConstFloatPrgm2;
    sfpi::vFloat j            = __builtin_rvtt_sfpmad(x.get(), inv_pi.get(), bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    const sfpi::vInt q        = sfpi::as<sfpi::vInt>(j);
    j                         = j - bias;
    return signed_sin<DestFp32>(k, cody_waite<sin_reduction>(x, j), q);
}

// cos(x): j = 2 round(x / pi + 1/2) - 1 (x * (1/pi) + 1/2 in one SFPMAD, the bias round, then 2 j - 1 in one).
template <bool DestFp32>
sfpi_inline sfpi::vFloat cos(const coefficients& k, const sfpi::vFloat x)
{
    const sfpi::vFloat half    = sfpi::sFloat16b(0.5f);
    const sfpi::vFloat inv_pi  = sfpi::vConstFloatPrgm2;
    const sfpi::vFloat neg_one = -1.0f;
    sfpi::vFloat j             = __builtin_rvtt_sfpmad(x.get(), inv_pi.get(), half.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    j                          = j + rounding_bias;
    const sfpi::vInt q         = sfpi::as<sfpi::vInt>(j);
    j                          = j + -rounding_bias;
    const sfpi::vFloat two     = sfpi::sFloat16b(2.0f);
    j                          = __builtin_rvtt_sfpmad(j.get(), two.get(), neg_one.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    return signed_sin<DestFp32>(k, cody_waite<cos_reduction>(x, j), q);
}
#endif

// The shared shape of vec_function<Sin> and vec_function<Cos>.
template <bool Cos>
struct trig_function
{
    template <vec_params P>
    static void init()
    {
#if LLK2_SFPU_THREAD
        constexpr const reduction& r = Cos ? cos_reduction : sin_reduction;
        sfpi::vConstFloatPrgm0       = r.p2;
        sfpi::vConstFloatPrgm1       = r.p3;
        sfpi::vConstFloatPrgm2       = frac_1_pi;
#endif
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop loop)
    {
        const coefficients k = load_coefficients<P.dest_fp32>();
        loop(
            [&]() __attribute__((always_inline))
            {
                const sfpi::vFloat x = sfpi::dst_reg[0];
                if constexpr (Cos)
                {
                    sfpi::dst_reg[0] = cos<P.dest_fp32>(k, x);
                }
                else
                {
                    sfpi::dst_reg[0] = sin<P.dest_fp32>(k, x);
                }
            });
    }
#endif
};

} // namespace trig_detail

template <>
struct vec_function<VecFunction::Sin> : trig_detail::trig_function<false>
{
};

template <>
struct vec_function<VecFunction::Cos> : trig_detail::trig_function<true>
{
};

} // namespace llk::llk_lib
