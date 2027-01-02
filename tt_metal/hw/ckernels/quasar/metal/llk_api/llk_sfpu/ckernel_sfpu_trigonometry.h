// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sqrt.h"
#include "ckernel_sfpu_sqrt_custom.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_log1p.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_polyval.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel::sfpu {

template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_reciprocal_gt0_(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::approx_recip(x);
    sfpi::vFloat e = -x * y + 1.0f;
    y = y * e + y;
    if constexpr (is_fp32_dest_acc_en) {
        e = -x * y + 1.0f;
        y = y * e + y;
    }

    return y;
}

sfpi_inline sfpi::vFloat _sfpu_sqrt_endpoint_(sfpi::vFloat x) {
    // SQRT_23-bits from ckernel_sfpu_sqrt.h, specialized for endpoint reduction.
    // Valid-domain inputs are non-negative; callers handle domain errors afterward.
    // Zero naturally evaluates to zero.
    sfpi::vInt i = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i);

    sfpi::vFloat xy = x * y;
    sfpi::vFloat c = (-y) * xy;
    y = y * (sfpi::vConstFloatPrgm1 + c * (sfpi::vConstFloatPrgm2 + c));

    xy = x * y;
    sfpi::vFloat e = 1.0f + (-y) * xy;
    return e * (0.5f * xy) + xy;
}

constexpr float ASIN_ACOS_RECIP_ZERO_GUARD = 0x1p-30f;

// 16-bit Dest endpoint root: hardware sqrt plus one Newton step, y += (x - y*y) / (2y), on the hardware
// reciprocal. ASIN_ACOS_RECIP_ZERO_GUARD keeps x = 0 at 0 and is below the reciprocal's input precision for
// x >= 2^-9.
sfpi_inline sfpi::vFloat _sfpu_sqrt_endpoint_bf16_(sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::approx_sqrt(x);
    return (x - y * y) * sfpi::approx_recip(y + y + ASIN_ACOS_RECIP_ZERO_GUARD) + y;
}

// HW_SQRT selects the 16-bit Dest endpoint root (_sfpu_sqrt_endpoint_bf16_) over the fp32 one (_sfpu_sqrt_endpoint_).
template <bool HW_SQRT>
sfpi_inline sfpi::vFloat _sfpu_endpoint_sqrt_(sfpi::vFloat x) {
    if constexpr (HW_SQRT) {
        return _sfpu_sqrt_endpoint_bf16_(x);
    } else {
        return _sfpu_sqrt_endpoint_(x);
    }
}

// Both dest modes route through the fp32 bodies. For a 32-bit Dest their endpoint sqrt
// (_sfpu_sqrt_endpoint_) reads its seed/refinement constants from vConstIntPrgm0 / vConstFloatPrgm1 /
// vConstFloatPrgm2; a 16-bit Dest uses _sfpu_sqrt_endpoint_bf16_. The dest-acc template parameter is
// unused, kept for the signature.
template <bool is_fp32_dest_acc_en>
void asin_acos_init() {
    sfpi::vConstIntPrgm0 = 0x5f1110a0;
    sfpi::vConstFloatPrgm1 = 2.2825186f;
    sfpi::vConstFloatPrgm2 = 2.2533049f;
}

static const float PI = 3.1415927410125732f;
static const float PI_2 = 1.5707963705062866f;
static const float PI_4 = 0.7853981852531433f;
static const float FRAC_1_PI = 0.31830987334251404f;
static const float FRAC_2_PI = 0.6366197466850281f;

// Minimax coefficients of tan(a) = a + a * s * P(s), s = a*a, for a in [-pi/4, pi/4], highest order first.
// None is fp16/bf16-representable, so as a literal each costs an SFPLOADI pair per row (sfpi hoists no
// fp32 literal out of a row loop); calculate_tangent holds as many as the row's free LRegs allow and passes
// the rest as float, which materialises at its use exactly like the literal did.
struct TanPoly {
    // fp32 dest, degree 7 in s
    static constexpr float FP32_C6 = 0x1.fa9f82p-9f;
    static constexpr float FP32_C5 = 0x1.2b404p-10f;
    static constexpr float FP32_C4 = 0x1.4787dp-7f;
    static constexpr float FP32_C3 = 0x1.620abcp-6f;
    static constexpr float FP32_C2 = 0x1.ba5716p-5f;
    static constexpr float FP32_C1 = 0x1.111072p-3f;
    static constexpr float FP32_C0 = 0x1.555556p-2f;
    // 16-bit dest, degree 3 in s
    static constexpr float BF16_C2 = 0x1.4f1f4ep-4f;
    static constexpr float BF16_C1 = 0x1.02b98p-3f;
    static constexpr float BF16_C0 = 0x1.55953p-2f;
};

template <typename C6, typename C5, typename C4, typename C3, typename C2, typename C1, typename C0>
sfpi_inline sfpi::vFloat sfpu_tan_fp32(sfpi::vFloat a, sfpi::vInt i, C6 c6, C5 c5, C4 c4, C3 c3, C2 c2, C1 c1, C0 c0) {
    sfpi::vFloat s = a * a;

    // tan(x) for x in [-PI/4, PI/4]
    sfpi::vFloat t = c6;
    t = t * s + c5;
    t = t * s + c4;
    t = t * s + c3;
    t = t * s + c2;
    t = t * s + c1;
    t = t * s + c0;
    t = t * s;

    sfpi::vFloat r = t * a + a;

    v_if(i < 0) {
        // Compensated residual for the reciprocal-correction branch.
        // This preserves precision when tan(x) is near its poles.
        s = -1.0f * r + a;
        s = t * a + s;

        t = sfpi::approx_recip(r);

        // Newton-Raphson refinement.
        // e = 1 - r*t, then t <- t*(1 + e) = t*(2 - r*t)
        sfpi::vFloat e = -r * t + 1.0f;
        // Negate to get t = -1/r.
        t = -t * e - t;

        // Reconstruct tan from corrected reciprocal terms.
        r = r * t + 1.0f;
        r = s * t + r;
        r = r * t + t;
    }
    v_endif

    return r;
}

template <typename C2, typename C1, typename C0>
sfpi_inline sfpi::vFloat sfpu_tan_bf16(sfpi::vFloat a, sfpi::vInt i, C2 c2, C1 c1, C0 c0) {
    sfpi::vFloat s = a * a;

    // tan(x) for x in [-PI/4, PI/4]
    sfpi::vFloat t = c2;
    t = t * s + c1;
    t = t * s + c0;
    t = t * s;

    sfpi::vFloat r = t * a + a;

    v_if(i < 0) {
        t = sfpi::approx_recip(r);
        // Newton-Raphson refinement resulting in r = -1/r.
        sfpi::vFloat e = -r * t + 1.0f;
        // Negate to get t = -1/r.
        r = -t * e - t;
    }
    v_endif

    return r;
}

// The rounding bias and TanPoly coefficients tangent keeps across the rows: the row leaves four LRegs free on a 16-bit
// register, three on a 32-bit one. One more fails to compile ("there are too few lregs to hold live values").
template <bool IS_FP32>
struct TangentConstants {
    sfpi::vFloat rounding_bias = sfpi::sFloat16b(0x1.8p23f);
    sfpi::vFloat c2 = TanPoly::BF16_C2;
    sfpi::vFloat c1 = TanPoly::BF16_C1;
    sfpi::vFloat c0 = TanPoly::BF16_C0;
};
template <>
struct TangentConstants<true> {
    // A literal, not a register: it materialises at its use, one SFPLOADI per row.
    sfpi::sFloat16b rounding_bias = sfpi::sFloat16b(0x1.8p23f);
    sfpi::vFloat c6 = TanPoly::FP32_C6;
    sfpi::vFloat c5 = TanPoly::FP32_C5;
    sfpi::vFloat c4 = TanPoly::FP32_C4;
};

/** @brief Tangent math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct TangentMath {
    using value_type = sfpi::vFloat;

    // Kept across the rows.
    using Setup = TangentConstants<IS_FP32>;

    static void init_op() {
        // P2 and P3 of four-part Cody-Waite reduction by PI/2.
        sfpi::vConstFloatPrgm0 = -0x1.51p-22f;
        sfpi::vConstFloatPrgm1 = -0x1.0b4612p-34f;

        sfpi::vConstFloatPrgm2 = FRAC_2_PI;
    }

    sfpi_inline static Setup setup() { return {}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat v) {
        // Constants for four-stage Cody-Waite reduction with -PI/2 = P0 + P1 + P2 + P3
        const float P0 = -0x1.92p+0f;   // representable as bf16
        const float P1 = -0x1.fbp-12f;  // representable as fp16

        sfpi::vInt i;

        sfpi::vFloat inv_pio2 = sfpi::vConstFloatPrgm2;

        // j = round(v / (PI/2))
        // j = v * (2/PI) + 1.5*2**23 shifts the mantissa bits to give round-to-nearest.
        // Workaround for SFPI's insistence on generating SFPADDI+SFPMUL instead of SFPLOADI+SFPMAD here.
        // See tenstorrent/tt-metal#67160.
        sfpi::vFloat rounding_bias = setup.rounding_bias;
        sfpi::vFloat j =
            __builtin_rvtt_sfpmad(v.get(), inv_pio2.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

        // We need the LSB of the integer later, to determine the sign of the result.
        i = sfpi::as<sfpi::vInt>(j);

        // Shift mantissa bits back; j is now round(v / (PI/2)) in fp32.
        j += -rounding_bias;

        i <<= 31;

        // Four-stage Cody-Waite reduction; a = v - j * (PI/2).
        // P0 representable as bf16, P1 as fp16: a single SFPLOADI each.
        sfpi::vFloat a = v + j * P0;
        a = a + j * P1;
        a = a + j * sfpi::vConstFloatPrgm0;
        a = a + j * sfpi::vConstFloatPrgm1;

        if constexpr (IS_FP32) {
            // c3..c0 stay float literals: the row has no LReg left to hold them.
            a = sfpu_tan_fp32(
                a,
                i,
                setup.c6,
                setup.c5,
                setup.c4,
                TanPoly::FP32_C3,
                TanPoly::FP32_C2,
                TanPoly::FP32_C1,
                TanPoly::FP32_C0);
        } else {
            a = sfpu_tan_bf16(a, i, setup.c2, setup.c1, setup.c0);
            a = sfpi::convert<sfpi::vFloat16b>(a, sfpi::RoundMode::Nearest);
        }
        return a;
    }
};

/** @brief Math of op::Tangent on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Tangent, LAYOUT> {
    using type = TangentMath<LAYOUT == sfpi::DataLayout::F32>;
};

// Row loop of calculate_tangent. rb is the 1.5*2^23 rounding bias and c... the polynomial coefficients of
// sfpu_tan_fp32 / sfpu_tan_bf16; each is an sfpi::vFloat the caller bound before the loop (LReg-resident)
// or a literal, which materialises at its use.
template <bool is_fp32_dest_acc_en, int ITERATIONS, typename RB, typename... C>
inline void _calculate_tangent_rows_(RB rb, C... c) {
    // Constants for four-stage Cody-Waite reduction with -PI/2 = P0 + P1 + P2 + P3
    const float P0 = -0x1.92p+0f;   // representable as bf16
    const float P1 = -0x1.fbp-12f;  // representable as fp16

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vInt i;

        sfpi::vFloat inv_pio2 = sfpi::vConstFloatPrgm2;

        // j = round(v / (PI/2))
        // j = v * (2/PI) + 1.5*2**23 shifts the mantissa bits to give round-to-nearest.
        // Workaround for SFPI's insistence on generating SFPADDI+SFPMUL instead of SFPLOADI+SFPMAD here.
        // See tenstorrent/tt-metal#67160.
        sfpi::vFloat rounding_bias = rb;
        sfpi::vFloat j =
            __builtin_rvtt_sfpmad(v.get(), inv_pio2.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

        // We need the LSB of the integer later, to determine the sign of the result.
        i = sfpi::as<sfpi::vInt>(j);

        // Shift mantissa bits back; j is now round(v / (PI/2)) in fp32.
        j += -rounding_bias;

        i <<= 31;

        // Four-stage Cody-Waite reduction; a = v - j * (PI/2).
        // P0 representable as bf16, P1 as fp16: a single SFPLOADI each.
        sfpi::vFloat a = v + j * P0;
        a = a + j * P1;
        a = a + j * sfpi::vConstFloatPrgm0;
        a = a + j * sfpi::vConstFloatPrgm1;

        if constexpr (is_fp32_dest_acc_en) {
            a = sfpu_tan_fp32(a, i, c...);
        } else {
            a = sfpu_tan_bf16(a, i, c...);
            a = sfpi::convert<sfpi::vFloat16b>(a, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_tangent() {
    // Loop-invariant constants loaded once per call instead of per row (see TanPoly): the row leaves
    // three LRegs free on an fp32 dest (three fp32 coefficients, an SFPLOADI pair each) and four on a
    // 16-bit dest (all three coefficients and the rounding bias). One more hoisted value fails to compile
    // ("there are too few lregs to hold live values").
    const auto rounding_bias = sfpi::sFloat16b(0x1.8p23f);
    if constexpr (is_fp32_dest_acc_en) {
        const sfpi::vFloat c6 = TanPoly::FP32_C6;
        const sfpi::vFloat c5 = TanPoly::FP32_C5;
        const sfpi::vFloat c4 = TanPoly::FP32_C4;
        _calculate_tangent_rows_<true, ITERATIONS>(
            rounding_bias, c6, c5, c4, TanPoly::FP32_C3, TanPoly::FP32_C2, TanPoly::FP32_C1, TanPoly::FP32_C0);
    } else {
        const sfpi::vFloat rb = rounding_bias;
        const sfpi::vFloat c2 = TanPoly::BF16_C2;
        const sfpi::vFloat c1 = TanPoly::BF16_C1;
        const sfpi::vFloat c0 = TanPoly::BF16_C0;
        _calculate_tangent_rows_<false, ITERATIONS>(rb, c2, c1, c0);
    }
}

/** @brief Dest tangent op type: its own row loop, not unrolled because the row is long. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<TangentMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<TangentMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { TangentMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = TangentMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

/** @brief Coefficients of sin(a) = a + a^3 (C0 + a^2 (C1 + a^2 (C2 + a^2 C3))) on [0, PI/2], per precision. */
template <bool IS_FP32>
struct SinePolynomial {
    sfpi::vFloat C2 = -0x1.8b10a4p-13f;
    sfpi::vFloat C1 = 0x1.10c2a2p-7f;
    sfpi::vFloat C0 = -0x1.5554a4p-3f;
};
template <>
struct SinePolynomial<true> {
    sfpi::vFloat C3 = 0x1.5dc908p-19f;
    sfpi::vFloat C2 = -0x1.9f70fp-13f;
    sfpi::vFloat C1 = 0x1.110edap-7f;
    sfpi::vFloat C0 = -0x1.55554cp-3f;
};

/** @brief Sine math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct SineMath {
    using value_type = sfpi::vFloat;

    // Kept in registers across the rows.
    using Setup = SinePolynomial<IS_FP32>;

    static void init_op() {
        // P2 and P3 of four-part Cody-Waite reduction by PI.
        sfpi::vConstFloatPrgm0 = -0x1.51p-21f;
        sfpi::vConstFloatPrgm1 = -0x1.0b4612p-33f;

        sfpi::vConstFloatPrgm2 = FRAC_1_PI;
    }

    sfpi_inline static Setup setup() { return {}; }

    // 1. Reduce argument using a four-stage Cody-Waite reduction to the interval [-PI/2, PI/2].
    // 2. Use odd symmetry (sin(-x) = -sin(x)) via quadrant/sign tracking.
    // 3. Evaluate sin(a) = a + a^3 (C0 + a^2 (C1 + a^2 (C2 + a^2 C3))) on [0, PI/2].
    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat v) {
        // Four-stage Cody-Waite reduction: -PI = P0 + P1 + vConstFloatPrgm0 + vConstFloatPrgm1.
        constexpr float P0 = -0x1.92p+1f;   // representable as bf16
        constexpr float P1 = -0x1.fbp-11f;  // representable as fp16

        // Workaround for SFPI's insistence on generating SFPADDI+SFPMUL instead of SFPLOADI+SFPMAD here.
        // See tenstorrent/tt-metal#67160.
        sfpi::vFloat rounding_bias = sfpi::sFloat16b(0x1.8p23f);
        sfpi::vFloat inv_pi = sfpi::vConstFloatPrgm2;

        // Compute j = round(v / PI).
        // First, j = v * (1 / PI) + 1.5*2^23 shifts the mantissa bits to give round-to-nearest.
        sfpi::vFloat j =
            __builtin_rvtt_sfpmad(v.get(), inv_pi.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

        // At this point, the mantissa bits of j contain the integer.
        // Store for later; the LSB determines the sign of the result.
        sfpi::vInt q = sfpi::as<sfpi::vInt>(j);
        // Shift mantissa bits back; j is now round(v / PI) in fp32.
        j = j - rounding_bias;

        // Four-stage Cody-Waite reduction; a = v + j * -PI.
        // P0 representable as bf16; generates a single SFPLOADI, filling NOP slot from previous SFPADDI.
        sfpi::vFloat a = v + j * P0;
        // P1 representable as fp16; generates a single SFPLOADI, filling NOP slot from previous SFPMAD.
        a = a + j * P1;
        a = a + j * sfpi::vConstFloatPrgm0;
        a = a + j * sfpi::vConstFloatPrgm1;

        q <<= 31;
        sfpi::vFloat s = a * a;
        a = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) ^ q);

        sfpi::vFloat r;
        if constexpr (IS_FP32) {
            r = setup.C3 * s + setup.C2;
            r = r * s + setup.C1;
            sfpi::vFloat c = a * s;
            r = r * s + setup.C0;
            r = r * c + a;
        } else {
            r = setup.C2 * s + setup.C1;
            sfpi::vFloat c = a * s;
            r = r * s + setup.C0;
            r = r * c + a;
            r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        }
        return r;
    }
};

/** @brief Math of op::Sine on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Sine, LAYOUT> {
    using type = SineMath<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_sine() {
    // 1. Reduce argument using a four-stage Cody-Waite reduction to the interval [-PI/2, PI/2].
    // 2. Use odd symmetry (sin(-x) = -sin(x)) via quadrant/sign tracking.
    // 3. Evaluate sin(a) = a + a^3 (C0 + a^2 (C1 + a^2 (C2 + a^2 C3))) on [0, PI/2].

    // Constants for four-stage Cody-Waite reduction with -PI = P0 + P1 + vConstFloatPrgm0 + vConstFloatPrgm1
    const float P0 = -0x1.92p+1f;   // representable as bf16
    const float P1 = -0x1.fbp-11f;  // representable as fp16

    sfpi::vFloat C3, C2, C1, C0;

    // Coefficients are chosen per destination precision target for sin(a) on [0, PI/2].
    if (is_fp32_dest_acc_en) {
        C3 = 0x1.5dc908p-19f;
        C2 = -0x1.9f70fp-13f;
        C1 = 0x1.110edap-7f;
        C0 = -0x1.55554cp-3f;
    } else {
        C2 = -0x1.8b10a4p-13f;
        C1 = 0x1.10c2a2p-7f;
        C0 = -0x1.5554a4p-3f;
    }

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];

        // Workaround for SFPI's insistence on generating SFPADDI+SFPMUL instead of SFPLOADI+SFPMAD here.
        // See tenstorrent/tt-metal#67160.
        sfpi::vFloat rounding_bias = sfpi::sFloat16b(0x1.8p23f);
        sfpi::vFloat inv_pi = sfpi::vConstFloatPrgm2;

        // Compute j = round(v / PI).
        // First, j = v * (1 / PI) + 1.5*2^23 shifts the mantissa bits to give round-to-nearest.
        sfpi::vFloat j =
            __builtin_rvtt_sfpmad(v.get(), inv_pi.get(), rounding_bias.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

        // At this point, the mantissa bits of j contain the integer.
        // Store for later; the LSB determines the sign of the result.
        sfpi::vInt q = sfpi::as<sfpi::vInt>(j);
        // Shift mantissa bits back; j is now round(v / PI) in fp32.
        j = j - rounding_bias;

        // Four-stage Cody-Waite reduction; a = v + j * -PI.
        // P0 representable as bf16; generates a single SFPLOADI, filling NOP slot from previous SFPADDI.
        sfpi::vFloat a = v + j * P0;
        // P1 representable as fp16; generates a single SFPLOADI, filling NOP slot from previous SFPMAD.
        a = a + j * P1;
        a = a + j * sfpi::vConstFloatPrgm0;
        a = a + j * sfpi::vConstFloatPrgm1;

        q <<= 31;
        sfpi::vFloat s = a * a;
        a = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) ^ q);

        sfpi::vFloat r;
        if (is_fp32_dest_acc_en) {
            r = C3 * s + C2;
            r = r * s + C1;
            sfpi::vFloat c = a * s;
            r = r * s + C0;
            r = r * c + a;
        } else {
            r = C2 * s + C1;
            sfpi::vFloat c = a * s;
            r = r * s + C0;
            r = r * c + a;
            r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}

/** @brief Dest sine op type: its own row loop, not unrolled because the row is long. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<SineMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<SineMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { SineMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = SineMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

/** @brief C0..C2 of the sin(a) polynomial as cosine uses it, per precision; C3 does not fit in a register there. */
template <bool IS_FP32>
struct CosinePolynomial {
    sfpi::vFloat C2 = IS_FP32 ? -0x1.9f70fp-13f : -0x1.8b10a4p-13f;
    sfpi::vFloat C1 = IS_FP32 ? 0x1.110edap-7f : 0x1.10c2a2p-7f;
    sfpi::vFloat C0 = IS_FP32 ? -0x1.55554cp-3f : -0x1.5554a4p-3f;
};

/** @brief Cosine math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct CosineMath {
    using value_type = sfpi::vFloat;

    // Kept in registers across the rows.
    using Setup = CosinePolynomial<IS_FP32>;

    static void init_op() {
        // P2 and P3 of four-part Cody-Waite reduction by PI/2.
        sfpi::vConstFloatPrgm0 = -0x1.51p-22f;
        sfpi::vConstFloatPrgm1 = -0x1.0b4612p-34f;

        sfpi::vConstFloatPrgm2 = FRAC_1_PI;
    }

    sfpi_inline static Setup setup() { return {}; }

    // 1. Build an odd quadrant index j for PI/2-based reduction.
    // 2. Reduce to a in [-PI/2, PI/2] and fold sign from the quadrant parity.
    // 3. Evaluate sin(a) polynomial and use identity cos(x) = sin(x + PI/2).
    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat v) {
        // Four-stage Cody-Waite reduction: -PI/2 = P0 + P1 + vConstFloatPrgm0 + vConstFloatPrgm1.
        constexpr float P0 = -0x1.92p+0f;      // representable as bf16
        constexpr float P1 = -0x1.fbp-12f;     // representable as fp16
        constexpr float C3 = 0x1.5dc908p-19f;  // fp32 only

        // Start from j = v * (1 / PI) + 0.5; after bias-round and 2*j - 1, j is an odd quadrant index.
        sfpi::vFloat inv_pi = sfpi::vConstFloatPrgm2;
        sfpi::vFloat j = v * inv_pi + 0.5f;

        // rounding_bias shifts mantissa bits to perform round-to-nearest.
        // #55065: sfpi::round should offer no int debiasing
        sfpi::vFloat rounding_bias = 12582912.0f;
        j = j + rounding_bias;

        // At this point, the mantissa bits of j contain the rounded integer.
        // Store for later; the LSB tracks quadrant parity for sign selection.
        // #55065: sfpi::round should offer no int debiasing
        sfpi::vInt q = sfpi::as<sfpi::vInt>(j);

        j = j - rounding_bias;

        // #55060: Compiler optimizes to imul/iadd
        j = __builtin_rvtt_sfpmad(
            j.get(), sfpi::vFloat(2.0f).get(), sfpi::vFloat(-1.0f).get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

        // Four-stage Cody-Waite reduction; a = v + j * -PI / 2.
        // P0 representable as bf16; generates a single SFPLOADI, filling NOP slot from previous SFPADDI.
        sfpi::vFloat a = v + j * P0;
        // P1 representable as fp16; generates a single SFPLOADI, filling NOP slot from previous SFPMAD.
        a = a + j * P1;
        a = a + j * sfpi::vConstFloatPrgm0;
        a = a + j * sfpi::vConstFloatPrgm1;

        q <<= 31;
        sfpi::vFloat s = a * a;
        a = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) ^ q);

        sfpi::vFloat r;
        if constexpr (IS_FP32) {
            r = C3 * s + setup.C2;
            r = r * s + setup.C1;
            sfpi::vFloat c = a * s;
            r = r * s + setup.C0;
            r = r * c + a;
        } else {
            r = setup.C2 * s + setup.C1;
            sfpi::vFloat c = a * s;
            r = r * s + setup.C0;
            r = r * c + a;
            r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        }
        return r;
    }
};

/** @brief Math of op::Cosine on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Cosine, LAYOUT> {
    using type = CosineMath<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_cosine() {
    // 1. Build an odd quadrant index j for PI/2-based reduction.
    // 2. Reduce to a in [-PI/2, PI/2] and fold sign from the quadrant parity.
    // 3. Evaluate sin(a) polynomial and use identity cos(x) = sin(x + PI/2).

    // Constants for four-stage Cody-Waite reduction with -PI/2 = P0 + P1 + vConstFloatPrgm0 + vConstFloatPrgm1
    const float P0 = -0x1.92p+0f;   // representable as bf16
    const float P1 = -0x1.fbp-12f;  // representable as fp16

    sfpi::vFloat C2, C1, C0;
    float C3;  // Cannot keep this in a register in 7.73.0, which
               // removes -1.0f constant. After sfpi 7.73.0
               // lands we'll have vConstFloatPrgm3 to hold this value

    if constexpr (is_fp32_dest_acc_en) {
        // Constants for sin(a) = a + a^3 (C0 + a^2 (C1 + a^2 (C2 + a^2 C3))) on [0, PI/2].
        C3 = 0x1.5dc908p-19f;
        C2 = -0x1.9f70fp-13f;
        C1 = 0x1.110edap-7f;
        C0 = -0x1.55554cp-3f;
    } else {
        C2 = -0x1.8b10a4p-13f;
        C1 = 0x1.10c2a2p-7f;
        C0 = -0x1.5554a4p-3f;
    }

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];

        // Start from j = v * (1 / PI) + 0.5; after bias-round and 2*j - 1, j is an odd quadrant index.
        sfpi::vFloat inv_pi = sfpi::vConstFloatPrgm2;
        sfpi::vFloat j = v * inv_pi + 0.5f;

        // rounding_bias shifts mantissa bits to perform round-to-nearest.
        // #55065: sfpi::round should offer no int debiasing
        sfpi::vFloat rounding_bias = 12582912.0f;
        j = j + rounding_bias;

        // At this point, the mantissa bits of j contain the rounded integer.
        // Store for later; the LSB tracks quadrant parity for sign selection.
        // #55065: sfpi::round should offer no int debiasing
        sfpi::vInt q = sfpi::as<sfpi::vInt>(j);

        j = j - rounding_bias;

        // #55060: Compiler optimizes to imul/iadd
        j = __builtin_rvtt_sfpmad(
            j.get(), sfpi::vFloat(2.0f).get(), sfpi::vFloat(-1.0f).get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

        // Four-stage Cody-Waite reduction; a = v + j * -PI / 2.
        // P0 representable as bf16; generates a single SFPLOADI, filling NOP slot from previous SFPADDI.
        sfpi::vFloat a = v + j * P0;
        // P1 representable as fp16; generates a single SFPLOADI, filling NOP slot from previous SFPMAD.
        a = a + j * P1;
        a = a + j * sfpi::vConstFloatPrgm0;
        a = a + j * sfpi::vConstFloatPrgm1;

        q <<= 31;
        sfpi::vFloat s = a * a;
        a = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) ^ q);

        sfpi::vFloat r;
        if constexpr (is_fp32_dest_acc_en) {
            r = C3 * s + C2;
            r = r * s + C1;
            sfpi::vFloat c = a * s;
            r = r * s + C0;
            r = r * c + a;
        } else {
            r = C2 * s + C1;
            sfpi::vFloat c = a * s;
            r = r * s + C0;
            r = r * c + a;
            r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}

/** @brief Dest cosine op type: its own row loop, not unrolled because the row is long. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<CosineMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<CosineMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { CosineMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = CosineMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

sfpi_inline sfpi::vFloat sfpu_atan_fp32(sfpi::vFloat x) {
    sfpi::vFloat r;
    sfpi::vFloat p;
    sfpi::vFloat s;
    sfpi::vFloat a;
    sfpi::vFloat ax;
    sfpi::vFloat pio2;

    ax = sfpi::setsgn(x, 0);
    a = ax;
    sfpi::vInt e = sfpi::exexp(a);

    v_if(e >= 0) {
        // Use a = 0 for the pi/2 asymptote; NaNs remain NaN.
        a = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) - 1) * 0.0f;

        // atan(|x|) rounds to pi/2 for |x| >= 2^26, so skip the reciprocal there.
        // This also avoids the inf * 0 residual produced when approx_recip
        // underflows to zero for very large finite values or infinity.
        v_if(e < 26) { a = _sfpu_reciprocal_gt0_<true>(ax); }
        v_endif
    }
    v_endif

    // Minimax approximation of atan(a) on [0, 1].
    {
        p = 0x1.01cp-8f;
        s = a * a;
        sfpi::vFloat c6 = -0x1.4bcp-6f;
        p = __builtin_rvtt_sfpmad(p.get(), s.get(), c6.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c5 = 0x1.93p-5f;
        p = __builtin_rvtt_sfpmad(p.get(), s.get(), c5.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c4 = -0x1.48cp-4f;
        p = __builtin_rvtt_sfpmad(p.get(), s.get(), c4.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c3 = 0x1.bd4p-4f;
        p = __builtin_rvtt_sfpmad(p.get(), s.get(), c3.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat c2 = -0x1.24p-3f;
        p = __builtin_rvtt_sfpmad(p.get(), s.get(), c2.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
        sfpi::vFloat a3 = s * a;
        p = p * s + sfpi::vConstFloatPrgm1;
        p = p * s + sfpi::vConstFloatPrgm2;
        pio2 = PI_2;
        r = p * a3 + a;
    }

    // atan(|x|) = pi/2 - atan(1/|x|) for |x| >= 1.
    v_if(e >= 0) { r = pio2 - r; }
    v_endif

    r = sfpi::copysgn(r, x);

    return r;
}

/** @brief Atan math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct AtanMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        sfpi::vConstFloatPrgm1 = 0x1.999384p-3f;
        sfpi::vConstFloatPrgm2 = -0x1.555552p-2f;
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in) {
        sfpi::vFloat result;

        // The fp32 body is both faster and more accurate than the former bf16-only path
        // (_sfpu_reciprocal_<2>, fp32 coefficient pairs, NaN guard): run it for every dest mode
        // and round once for a 16-bit Dest.
        result = sfpu_atan_fp32(in);
        if constexpr (!IS_FP32) {
            // The fp32 body's copysgn hands a NaN the input's sign; the former 16-bit path returned
            // +qNaN. Keep that: |atan| is at most pi/2, so the only non-finite result is a NaN.
            // Quasar: sfpi::is_finite spelled out (its nearby() compare leaves the lane mask
            // unchanged on Quasar, as in ckernel_sfpu_isinf_isnan.h).
            v_if(sfpi::exexp(result, sfpi::ExponentMode::Biased) >= 255) { result = sfpi::setsgn(result, 0 /* sgn */); }
            v_endif;
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        return result;
    }
};

/** @brief Math of op::Atan on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Atan, LAYOUT> {
    using type = AtanMath<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_atan() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::vFloat result;

        // The fp32 body is both faster and more accurate than the former bf16-only path
        // (_sfpu_reciprocal_<2>, fp32 coefficient pairs, NaN guard): run it for every dest mode
        // and round once for a 16-bit Dest.
        result = sfpu_atan_fp32(in);
        if constexpr (!is_fp32_dest_acc_en) {
            // The fp32 body's copysgn hands a NaN the input's sign; the former 16-bit path returned
            // +qNaN. Keep that: |atan| is at most pi/2, so the only non-finite result is a NaN.
            // Quasar: sfpi::is_finite spelled out (its nearby() compare leaves the lane mask
            // unchanged on Quasar, as in ckernel_sfpu_isinf_isnan.h).
            v_if(sfpi::exexp(result, sfpi::ExponentMode::Biased) >= 255) { result = sfpi::setsgn(result, 0 /* sgn */); }
            v_endif
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

/** @brief Dest atan op type: its own row loop, not unrolled because the row is long. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<AtanMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<AtanMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { AtanMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = AtanMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

// HW_SQRT: take the 16-bit Dest endpoint root, see _sfpu_endpoint_sqrt_.
template <bool HW_SQRT = false>
sfpi_inline sfpi::vFloat sfpu_asin_fp32(sfpi::vFloat x) {
    sfpi::lreg_pressure _;

    sfpi::vFloat r;
    sfpi::vFloat ax = sfpi::abs(x);
    sfpi::vFloat d = 1.0f - ax;
    sfpi::vFloat cutoff = 0.5625f;
    sfpi::vFloat half_d = d * 0.5f;
    sfpi::vFloat t = ax - cutoff;

    // Reduce the endpoint region using asin(|x|) = pi/2 - 2*asin(sqrt((1 - |x|)/2)).
    sfpi::vFloat z = _sfpu_endpoint_sqrt_<HW_SQRT>(half_d);

    v_if(t < 0.0f) { z = ax; }
    v_endif

    // Minimax approximation of asin(z) on [0, 0.5625].
    sfpi::vFloat s = z * z;
    sfpi::vFloat p = 0x1.9e0000p-5f;
    sfpi::vFloat c = 0x1.364p-6f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.7dcp-5f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.329a74p-4f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.55578cp-3f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    sfpi::vFloat neg_two = -2.0f;
    p *= s;
    sfpi::vFloat pio2 = PI_2;
    r = __builtin_rvtt_sfpmad(p.get(), z.get(), z.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

    // Undo the endpoint reduction and restore the input sign.
    v_if(t >= 0.0f) { r = pio2 + neg_two * r; }
    v_endif

    r = sfpi::copysgn(r, x);

    // Domain error for |x| > 1.
    v_if(half_d < 0.0f) { r = std::numeric_limits<float>::quiet_NaN(); }
    v_endif

    return r;
}

// HW_SQRT: take the 16-bit Dest endpoint root, see _sfpu_endpoint_sqrt_.
template <bool HW_SQRT = false>
sfpi_inline sfpi::vFloat sfpu_acos_fp32(sfpi::vFloat x) {
    sfpi::vFloat r;
    sfpi::vFloat ax = sfpi::abs(x);
    sfpi::vFloat d = 1.0f - ax;
    sfpi::vFloat cutoff = 0.5625f;
    sfpi::vFloat half_d = d * 0.5f;
    sfpi::vFloat t = ax - cutoff;

    // Reduce the endpoint region with sqrt((1 - |x|)/2); the sign mapping below
    // reconstructs acos(x) for both signs of x.
    sfpi::vFloat z = _sfpu_endpoint_sqrt_<HW_SQRT>(half_d);

    v_if(t < 0.0f) { z = ax; }
    v_endif

    // Minimax approximation of asin(z) on [0, 0.5625].
    sfpi::vFloat s = z * z;
    sfpi::vFloat p = 0x1.830p-5f;
    sfpi::vFloat c = 0x1.ca0000p-8f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.158p-5f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.6acp-5f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.33411ep-4f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    c = 0x1.555552p-3f;
    p = __builtin_rvtt_sfpmad(p.get(), s.get(), c.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
    sfpi::vUInt x_bits = sfpi::as<sfpi::vUInt>(x);
    sfpi::vUInt t_bits = sfpi::as<sfpi::vUInt>(t);
    x_bits ^= t_bits;
    p *= s;
    // copysgn observes the XORed sign bit: sign(z) = sign(x) XOR sign(t).
    // This selects the central pi/2 +/- asin(ax) mapping and the endpoint sign.
    z = sfpi::copysgn(z, sfpi::as<sfpi::vFloat>(x_bits));
    r = __builtin_rvtt_sfpmad(p.get(), z.get(), z.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

    // Add pi/2 in the central interval and at the negative endpoint.
    sfpi::vUInt pio2_bits = sfpi::as<sfpi::vUInt>(z);
    pio2_bits |= t_bits;
    sfpi::vFloat pio2_pred = sfpi::as<sfpi::vFloat>(pio2_bits);
    v_if(pio2_pred < 0.0f) { r += PI_2; }
    v_endif

    // Endpoint reconstruction.
    v_if(t >= 0.0f) { r += r; }
    v_endif

    // Domain error for |x| > 1.
    v_if(half_d < 0.0f) { r = std::numeric_limits<float>::quiet_NaN(); }
    v_endif

    return r;
}

/** @brief Asin math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct AsinMath {
    using value_type = sfpi::vFloat;

    static void init_op() { asin_acos_init<IS_FP32>(); }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in) {
        sfpi::vFloat result;

        // One body for both widths, in fp32 arithmetic; a 16-bit layout takes the hardware-sqrt endpoint
        // (_sfpu_sqrt_endpoint_bf16_) and rounds once to bf16.
        result = sfpu_asin_fp32<!IS_FP32 /*HW_SQRT*/>(in);
        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        return result;
    }
};

/** @brief Math of op::Asin on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Asin, LAYOUT> {
    using type = AsinMath<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_asin() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::vFloat result;

        // One body for both dest modes, in fp32 arithmetic; a 16-bit Dest takes the hardware-sqrt endpoint
        // (_sfpu_sqrt_endpoint_bf16_) and rounds once to bf16.
        result = sfpu_asin_fp32<!is_fp32_dest_acc_en /*HW_SQRT*/>(in);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

/** @brief Dest asin op type: its own row loop, not unrolled because the row is long. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<AsinMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<AsinMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { AsinMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = AsinMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

// The bare inits do not know the dest mode, so they prime the 32-bit Dest endpoint sqrt's program
// registers as well (asin_acos_init ignores its template parameter).
inline void asin_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    asin_acos_init<false /* is_fp32_dest_acc_en, unused */>();
}

inline void acos_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    asin_acos_init<false /* is_fp32_dest_acc_en, unused */>();
}

// Whether BF16 DEST runs the generated acos kernel as one call over the whole tile.
inline constexpr bool acos_bf16_whole_tile = false;

/** @brief Acos math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct AcosMath {
    using value_type = sfpi::vFloat;

    static void init_op() { asin_acos_init<IS_FP32>(); }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in) {
        sfpi::vFloat result;

        // One body for both widths, in fp32 arithmetic; a 16-bit layout takes the hardware-sqrt endpoint
        // (_sfpu_sqrt_endpoint_bf16_) and rounds once to bf16.
        result = sfpu_acos_fp32<!IS_FP32 /*HW_SQRT*/>(in);
        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        return result;
    }
};

/** @brief Math of op::Acos on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Acos, LAYOUT> {
    using type = AcosMath<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_acos() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::vFloat result;

        // One body for both dest modes, in fp32 arithmetic; a 16-bit Dest takes the hardware-sqrt endpoint
        // (_sfpu_sqrt_endpoint_bf16_) and rounds once to bf16.
        result = sfpu_acos_fp32<!is_fp32_dest_acc_en /*HW_SQRT*/>(in);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

/** @brief Dest acos op type: its own row loop, not unrolled because the row is long. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<AcosMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<AcosMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { AcosMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = AcosMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

// computes exp(abs(x))/4 without overflow
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_quarter_exp_abs_(sfpi::vFloat x) {
    // j = x * log2(e); i = round(abs(j)); j = (float)i;
    sfpi::vFloat j = x * sfpi::vConstFloatPrgm0;
    sfpi::vFloat a = sfpi::setsgn(x, 0);
    // Rounds the absolute value of j, clamped to [0, 255].
    sfpi::vMag m = sfpi::convert<sfpi::vUInt8>(j, sfpi::RoundMode::Nearest);
    j = sfpi::convert<sfpi::vFloat>(m, sfpi::RoundMode::Nearest);
    sfpi::vInt i = m;

    sfpi::vFloat r, f;

    if constexpr (!is_fp32_dest_acc_en) {
        f = j * sfpi::vConstFloatPrgm1 + a;  // f = a - j * ln(2)

        r = 0.038877178f;
        r = r * f + 0.168174848f;
        i += 125;
        r = r * f + sfpi::vConstFloatPrgm2;
        r = r * f + 0.999963462f;

    } else {
        f = j * sfpi::vConstFloatPrgm1 + a;  // f = a - j * ln(2)_hi
        f = j * -1.42860677e-6f + f;         // f = f - j * ln(2)_lo

        r = 1.37805939e-3f;
        r = r * f + 8.37312452e-3f;
        r = r * f + 4.16695364e-2f;
        r = r * f + 1.66664720e-1f;
        r = r * f + sfpi::vConstFloatPrgm2;
        i += 125;
        r = r * f + 1.0f;
    }

    // Handle a * log2(e) >= 130, while propagating NaN.
    sfpi::vFloat y = a * std::numeric_limits<float>::infinity();
    r = r * f + 1.0f;

    v_if(i < 255) {
        // Keep reconstruction quarter-scaled: scale is 0.25 * 2**i. Avoids
        // materialising 2**i directly near overflow boundary.
        y = r * sfpi::as<sfpi::vFloat>(i << 23);
    }
    v_endif

    return y;
}

// Whether BF16 DEST runs the generated cosh kernel as one call over the whole tile.
inline constexpr bool cosh_bf16_whole_tile = false;

// t = exp(a); cosh(a) = 0.5 * (t + 1/t)
/** @brief Cosh math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct CoshMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        sfpi::vConstFloatPrgm0 = 1.442695f;  // log2(e) == 1 / ln(2)
        if constexpr (IS_FP32) {
            sfpi::vConstFloatPrgm1 = -0.693145752f;   // -ln(2)_hi
            sfpi::vConstFloatPrgm2 = 4.99999851e-1f;  // c2
        } else {
            sfpi::vConstFloatPrgm1 = -0.6931471805599453f;  // -ln(2)
            sfpi::vConstFloatPrgm2 = 0.500122011f;          // c2
        }
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        sfpi::vFloat a = sfpi::setsgn(x, 0);
        sfpi::vFloat q = _sfpu_quarter_exp_abs_<IS_FP32>(a);
        sfpi::vFloat r = _sfpu_reciprocal_gt0_<IS_FP32>(q);
        sfpi::vFloat y = q + q;
        r *= 0.125f;
        sfpi::vInt q_exp = sfpi::exexp(q);
        v_if(q_exp < 24) { y += r; }
        v_endif;

        if constexpr (!IS_FP32) {
            y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
        }

        return y;
    }
};

/** @brief Math of op::Cosh on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Cosh, LAYOUT> {
    using type = CoshMath<LAYOUT == sfpi::DataLayout::F32>;
};

// t = exp(a); cosh(a) = 0.5 * (t + 1/t)
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_cosh() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat a = sfpi::setsgn(x, 0);
        sfpi::vFloat q = _sfpu_quarter_exp_abs_<is_fp32_dest_acc_en>(a);
        sfpi::vFloat r = _sfpu_reciprocal_gt0_<is_fp32_dest_acc_en>(q);
        sfpi::vFloat y = q + q;
        r *= 0.125f;
        sfpi::vInt q_exp = sfpi::exexp(q);
        v_if(q_exp < 24) { y += r; }
        v_endif

        if constexpr (!is_fp32_dest_acc_en) {
            y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}

/** @brief Dest cosh op type: its own row loop, not unrolled because the row is long. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<CoshMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<CoshMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { CoshMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = CoshMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

// computes expm1(abs(x))/4 without overflow
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_quarter_expm1_abs_(sfpi::vFloat x) {
    sfpi::vFloat j = x * sfpi::vConstFloatPrgm0;  // j = x * log2(e)
    sfpi::vFloat a = sfpi::setsgn(x, 0);
    // Rounds the absolute value of j, clamped to [0, 255].
    sfpi::vMag m = sfpi::convert<sfpi::vUInt8>(j, sfpi::RoundMode::Nearest);
    j = sfpi::convert<sfpi::vFloat>(m, sfpi::RoundMode::Nearest);
    sfpi::vInt i = m;

    sfpi::vFloat r, s, f, w, y, scale, bias, c0;

    if constexpr (!is_fp32_dest_acc_en) {
        f = j * sfpi::vConstFloatPrgm1 + a;  // f = a - j * ln(2)

        r = 8.361816406e-03f;
        r = r * f + 4.177856445e-02f;
        s = f * f;  // hide SFPMAD latency
        r = r * f + sfpi::vConstFloatPrgm2;
        c0 = 0.5f;
        r = __builtin_rvtt_sfpmad(r.get(), f.get(), c0.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

    } else {
        f = j * sfpi::vConstFloatPrgm1 + a;  // f = a - j * ln(2)_hi
        f = j * -1.42860677e-6f + f;         // f = f - j * ln(2)_lo

        r = 1.974105835e-04f;
        r = r * f + 1.393107930e-3f;
        r = r * f + 8.333439939e-3f;
        r = r * f + 4.166680202e-2f;
        s = f * f;  // hide SFPMAD latency
        r = r * f + sfpi::vConstFloatPrgm2;
        r = r * f + 4.999999702e-1f;
    }

    w = 0.25f;
    r = r * s + f;

    // Keep reconstruction quarter-scaled: scale is 0.25 * 2**i. Avoids
    // materialising 2**i directly near overflow boundary.
    scale = sfpi::as<sfpi::vFloat>((i << 23) + sfpi::as<sfpi::vInt>(w));
    bias = scale - w;
    // Handle a * log2(e) >= 130, while propagating NaN.
    y = a * std::numeric_limits<float>::infinity();

    v_if(i < 130) { y = r * scale + bias; }
    v_endif

    return y;
}

// a = abs(x); t = expm1(a); sinh(a) = 0.5 * (t + t / (t + 1))
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_sinh_(sfpi::vFloat x) {
    sfpi::vFloat q = _sfpu_quarter_expm1_abs_<is_fp32_dest_acc_en>(x);
    sfpi::vFloat e = 4.0f * q + 1.0f;

    sfpi::vFloat r = _sfpu_reciprocal_gt0_<is_fp32_dest_acc_en>(e);

    // t < 2^-25: t + 1 rounds to 1, so sinh(x) rounds to x. Since q = t / 4, this is q < 2^-27.
    sfpi::vFloat y = x;
    sfpi::vInt q_exp = sfpi::exexp(q);
    v_if(q_exp >= -27) {
        // t >= 2^25: t + 1 rounds to t, so sinh(abs(x)) = expm1(abs(x)) / 2 = 2q.
        y = q + q;
        v_if(q_exp < 23) {
            // Middle range: sinh(abs(x)) = 0.5t + 0.5t/(t+1), with t = 4q.
            y = y * r + y;
        }
        v_endif
    }
    v_endif
    return sfpi::copysgn(y, x);
}

/** @brief Sinh math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct SinhMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        sfpi::vConstFloatPrgm0 = 1.442695f;  // log2(e) == 1 / ln(2)
        if constexpr (IS_FP32) {
            sfpi::vConstFloatPrgm1 = -0.693145752f;    // -ln(2)_hi
            sfpi::vConstFloatPrgm2 = 1.666667163e-1f;  // c1
        } else {
            sfpi::vConstFloatPrgm1 = -0.6931471805599453f;  // -ln(2)
            sfpi::vConstFloatPrgm2 = 1.666259766e-01f;      // c1
        }
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        sfpi::vFloat y = _sfpu_sinh_<IS_FP32>(x);

        if constexpr (!IS_FP32) {
            y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
        }

        return y;
    }
};

/** @brief Math of op::Sinh on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Sinh, LAYOUT> {
    using type = SinhMath<LAYOUT == sfpi::DataLayout::F32>;
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_sinh() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat y = _sfpu_sinh_<is_fp32_dest_acc_en>(sfpi::dst_reg[0]);

        if constexpr (!is_fp32_dest_acc_en) {
            y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}

/** @brief Dest sinh op type: its own row loop, not unrolled because the row is long. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<SinhMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<SinhMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { SinhMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = SinhMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

template <bool APPROXIMATION_MODE>
void sine_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // P2 and P3 of four-part Cody-Waite reduction by PI.
    sfpi::vConstFloatPrgm0 = -0x1.51p-21f;
    sfpi::vConstFloatPrgm1 = -0x1.0b4612p-33f;

    sfpi::vConstFloatPrgm2 = FRAC_1_PI;
}

template <bool APPROXIMATION_MODE>
void cosine_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // P2 and P3 of four-part Cody-Waite reduction by PI/2.
    sfpi::vConstFloatPrgm0 = -0x1.51p-22f;
    sfpi::vConstFloatPrgm1 = -0x1.0b4612p-34f;

    sfpi::vConstFloatPrgm2 = FRAC_1_PI;
}

template <bool APPROXIMATION_MODE>
void tangent_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // P2 and P3 of four-part Cody-Waite reduction by PI/2.
    sfpi::vConstFloatPrgm0 = -0x1.51p-22f;
    sfpi::vConstFloatPrgm1 = -0x1.0b4612p-34f;

    sfpi::vConstFloatPrgm2 = FRAC_2_PI;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void cosh_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    sfpi::vConstFloatPrgm0 = 1.442695f;  // log2(e) == 1 / ln(2)
    if constexpr (is_fp32_dest_acc_en) {
        sfpi::vConstFloatPrgm1 = -0.693145752f;   // -ln(2)_hi
        sfpi::vConstFloatPrgm2 = 4.99999851e-1f;  // c2
    } else {
        sfpi::vConstFloatPrgm1 = -0.6931471805599453f;  // -ln(2)
        sfpi::vConstFloatPrgm2 = 0.500122011f;          // c2
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void sinh_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    sfpi::vConstFloatPrgm0 = 1.442695f;  // log2(e) == 1 / ln(2)
    if constexpr (is_fp32_dest_acc_en) {
        sfpi::vConstFloatPrgm1 = -0.693145752f;    // -ln(2)_hi
        sfpi::vConstFloatPrgm2 = 1.666667163e-1f;  // c1
    } else {
        sfpi::vConstFloatPrgm1 = -0.6931471805599453f;  // -ln(2)
        sfpi::vConstFloatPrgm2 = 1.666259766e-01f;      // c1
    }
}

// Both dest modes run sfpu_atan_fp32, which reads its two lowest polynomial coefficients
// from vConstFloatPrgm1/2. The dest-acc template parameter is unused, kept for the signature.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void atan_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    sfpi::vConstFloatPrgm1 = 0x1.999384p-3f;
    sfpi::vConstFloatPrgm2 = -0x1.555552p-2f;
}

template <bool APPROXIMATION_MODE>
sfpi_inline sfpi::vFloat _sfpu_sine_maclaurin_series_(sfpi::vFloat val) {
    // Good for [-pi:pi]
    // Maclaurin series = x - x^3/3! + x^5/5! - x^7/7! + x^9/9! - x^11/11!
    sfpi::vFloat tmp = val;
    // x
    sfpi::vFloat output = tmp;
    // x^3/3!
    tmp = tmp * val * val;
    output += -0.166666666 * tmp;
    // x^5/5!
    tmp = tmp * val * val;
    output += 0.0083333333 * tmp;
    // x^7/7!
    tmp = tmp * val * val;
    output += -0.0001984126 * tmp;
    if constexpr (not APPROXIMATION_MODE) {
        // x^9/9!
        tmp = tmp * val * val;
        output += 0.0000027557 * tmp;
        // x^11/11!
        tmp = tmp * val * val;
        output += -0.00000002505 * tmp;
    }

    // Write out output
    return output;
}

template <bool APPROXIMATION_MODE>
sfpi_inline sfpi::vFloat _sfpu_cosine_maclaurin_series_(sfpi::vFloat val) {
    // Good for [-pi:pi]
    // Maclaurin series = 1 - x^2/2! + x^4/4! - x^6/6! + x^8/8! - x^10/10! + x^12/12!
    // 1
    sfpi::vFloat output = 1.0f;
    // x^2/2!
    sfpi::vFloat tmp = val * val;
    output += -0.5 * tmp;
    // x^4/4!
    tmp = tmp * val * val;
    output += 0.0416666666 * tmp;
    // x^6/6!
    tmp = tmp * val * val;
    output += -0.0013888888 * tmp;
    if constexpr (not APPROXIMATION_MODE) {
        // x^8/8!
        tmp = tmp * val * val;
        output += 0.0000248015 * tmp;
        // x^10/10!
        tmp = tmp * val * val;
        output += -0.0000002755 * tmp;
    }

    // Write out output
    return output;
}

// Legacy implementation
// Candidate for removal in future versions. See https://github.com/tenstorrent/tt-llk/issues/225 for more details.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_sine_(const int iterations) {
    // SFPU microcode
    for (int d = 0; d < iterations; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        v = 0.318309886183791f * v;  // *1/pi to get number of pi rads.
        auto whole_v = sfpi::convert<sfpi::vSMag16>(v, sfpi::RoundMode::Nearest);
        auto whole_v_float = sfpi::convert<sfpi::vFloat>(whole_v, sfpi::RoundMode::Nearest);
        v = v - whole_v_float;
        v *= 3.141592653589793f;  // fractional * pi to get it in [-pi:pi]
        v = _sfpu_sine_maclaurin_series_<APPROXIMATION_MODE>(v);
        v_if((whole_v & 1) != 0) {
            // odd so flip the sign
            v *= -1;
        }
        v_endif
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}

// Legacy implementation, replaced by newer void _calculate_sine_() which produces more accurate results
// Candidate for removal in future versions. See https://github.com/tenstorrent/tt-llk/issues/225 for more details.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_cosine_(const int iterations) {
    // SFPU microcode
    for (int d = 0; d < iterations; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        v = 0.318309886183791f * v;  // *1/pi to get number of pi rads.
        auto whole_v = sfpi::convert<sfpi::vSMag16>(v, sfpi::RoundMode::Nearest);
        auto whole_v_float = sfpi::convert<sfpi::vFloat>(whole_v, sfpi::RoundMode::Nearest);
        v = v - whole_v_float;
        v *= 3.141592653589793f;  // fractional * pi to get it in [-pi:pi]
        v = _sfpu_cosine_maclaurin_series_<APPROXIMATION_MODE>(v);
        v_if((whole_v & 1) != 0) {
            // odd so flip the sign
            v *= -1;
        }
        v_endif
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}

// Self-contained square root for the inverse-hyperbolic kernels.
//
// The shared _calculate_sqrt_body_ stores its magic seed and Newton refinement
// constants in vConstIntPrgm0 / vConstFloatPrgm1 / vConstFloatPrgm2. Those same
// program registers are owned by the log1p polynomial (vConstFloatPrgm0/1/2)
// that asinh/acosh now route through, so the two cannot coexist in one pass.
// This helper bakes the magic seed and refinement constants in as immediates so
// it leaves the program registers untouched for log1p. Input is assumed >= 0
// (always true here: x*x + 1 for asinh, (x-1)*(x+1) for acosh with x >= 1).
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_sqrt_ge0_(sfpi::vFloat x) {
    // Fast inverse-square-root seed (same constant the shared sqrt kernel uses
    // for the high-precision path) followed by Newton-Raphson refinement of
    // y ~= 1 / sqrt(x): y <- y * (1.5 - 0.5 * x * y * y).
    sfpi::vFloat half_x = sfpi::addexp(x, -1);  // 0.5 * x
    sfpi::vInt i = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(0x5f1110a0 - i);

    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    if constexpr (is_fp32_dest_acc_en) {
        y = y * (1.5f - half_x * y * y);
    }

    // sqrt(x) = x / sqrt(x) = x * (1 / sqrt(x)). One Newton step on the product
    // form (a = x * y; a <- 0.5 * (a + x / a)) is folded as a <- a + 0.5 * (x - a*a) * y.
    sfpi::vFloat a = x * y;
    a = a + 0.5f * (x - a * a) * y;

    // sqrt(0) must be exactly 0; the reciprocal seed produces inf*0 = NaN there.
    v_if(x == 0.0f) { a = 0.0f; }
    v_endif
    return a;
}

// Whether BF16 DEST runs the generated acosh kernel as one call over the whole tile.
inline constexpr bool acosh_bf16_whole_tile = false;

// acosh(x) = log(x + sqrt(x^2 - 1)), reformulated through log1p to remove the
// absorption error at x -> 1+ and the x^2 overflow at large x. Three regions:
//   x < 1            -> NaN
//   x == 1           -> +0
//   1 < x < 1.5      -> log1p((x - 1) + sqrt((x - 1) * (x + 1)))  (small-(x-1) stable)
//   1.5 <= x < 2^28  -> log1p((x + sqrt(x^2 - 1)) - 1)            (safe reconstruction)
//   x >= 2^28        -> ln(2x) = log1p(2x - 1)                    (avoids x^2 overflow)
// LOG1P_LARGE is the threshold past which x^2 - 1 == x^2 to working precision and
// acosh(x) == ln(2x) to <1 ulp; using log1p(2x - 1) also dodges the x^2 overflow
// that makes the classic form return +inf for x >= ~1.84e19.
/** @brief Acosh math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct AcoshMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        // log1p owns the program registers.
        log1p_init<false /*APPROXIMATION_MODE*/, false /*FAST_APPROX*/, IS_FP32>();
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat inp) {
        constexpr float LOG1P_LARGE = 268435456.0f;  // 2^28
        constexpr float LN2 = 0.6931471805599453f;

        // Build the log1p argument per region, clamping the out-of-domain lanes
        // (x < 1) to a safe value so the shared log1p runs over the whole vector.
        // The x <= 1 lanes are overwritten with their exact results afterwards.
        //
        // arg = x - 1 is the common term in every region, so it is computed once
        // and the per-region sqrt term is accumulated onto it:
        //   x >= 2^28        -> arg = x - 1                 (large; acosh ~= LN2 +
        //                                                    log1p(x-1), +LN2 added later)
        //   1 < x < 2^28     -> arg += sqrt((x-1)(x+1))     (sqrt(x^2-1) without the
        //                                                    x^2-1 cancellation)
        // The large region falls through the predicated block and keeps arg = x-1.
        sfpi::vFloat arg = inp - 1.0f;
        v_if(inp < LOG1P_LARGE) { arg = arg + _sfpu_sqrt_ge0_<IS_FP32>((inp + 1.0f) * arg); }
        v_endif;

        // [FIX] Pass arg directly to log1p. The prior code round-tripped through
        // dst_reg[0] (store arg, reload), but on Quasar that mid-kernel Dest
        // store->reload returns the STALE pre-store value, so log1p ran on the
        // original input instead of the reduced arg (acosh collapsed to ~ln(1+x)).
        sfpi::vFloat res = calculate_log1p_fp32<IS_FP32>(arg);
        // Large region carries the extra ln(2) from acosh(x) ~= LN2 + ln(x).
        v_if(inp >= LOG1P_LARGE) { res = res + LN2; }
        v_endif;

        // Domain fix-ups: x == 1 -> +0, x < 1 -> NaN.
        v_if(inp == 1.0f) { res = 0.0f; }
        v_elseif(inp < 1.0f) { res = std::numeric_limits<float>::quiet_NaN(); }
        v_endif;

        if constexpr (!IS_FP32) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        return res;
    }
};

/** @brief Math of op::Acosh on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Acosh, LAYOUT> {
    using type = AcoshMath<LAYOUT == sfpi::DataLayout::F32>;
};

// acosh(x) = log(x + sqrt(x^2 - 1)), reformulated through log1p to remove the
// absorption error at x -> 1+ and the x^2 overflow at large x. Three regions:
//   x < 1            -> NaN
//   x == 1           -> +0
//   1 < x < 1.5      -> log1p((x - 1) + sqrt((x - 1) * (x + 1)))  (small-(x-1) stable)
//   1.5 <= x < 2^28  -> log1p((x + sqrt(x^2 - 1)) - 1)            (safe reconstruction)
//   x >= 2^28        -> ln(2x) = log1p(2x - 1)                    (avoids x^2 overflow)
// LOG1P_LARGE is the threshold past which x^2 - 1 == x^2 to working precision and
// acosh(x) == ln(2x) to <1 ulp; using log1p(2x - 1) also dodges the x^2 overflow
// that makes the classic form return +inf for x >= ~1.84e19.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_acosh() {
    constexpr float LOG1P_LARGE = 268435456.0f;  // 2^28
    constexpr float LN2 = 0.6931471805599453f;
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat inp = sfpi::dst_reg[0];

        // Build the log1p argument per region, clamping the out-of-domain lanes
        // (x < 1) to a safe value so the shared log1p runs over the whole vector.
        // The x <= 1 lanes are overwritten with their exact results afterwards.
        //
        // arg = x - 1 is the common term in every region, so it is computed once
        // and the per-region sqrt term is accumulated onto it:
        //   x >= 2^28        -> arg = x - 1                 (large; acosh ~= LN2 +
        //                                                    log1p(x-1), +LN2 added later)
        //   1 < x < 2^28     -> arg += sqrt((x-1)(x+1))     (sqrt(x^2-1) without the
        //                                                    x^2-1 cancellation)
        // The large region falls through the predicated block and keeps arg = x-1.
        sfpi::vFloat arg = inp - 1.0f;
        v_if(inp < LOG1P_LARGE) { arg = arg + _sfpu_sqrt_ge0_<is_fp32_dest_acc_en>((inp + 1.0f) * arg); }
        v_endif

        // [FIX] Pass arg directly to log1p. The prior code round-tripped through
        // dst_reg[0] (store arg, reload), but on Quasar that mid-kernel Dest
        // store->reload returns the STALE pre-store value, so log1p ran on the
        // original input instead of the reduced arg (acosh collapsed to ~ln(1+x)).
        sfpi::vFloat res = calculate_log1p_fp32<is_fp32_dest_acc_en>(arg);
        // Large region carries the extra ln(2) from acosh(x) ~= LN2 + ln(x).
        v_if(inp >= LOG1P_LARGE) { res = res + LN2; }
        v_endif

        // Domain fix-ups: x == 1 -> +0, x < 1 -> NaN.
        v_if(inp == 1.0f) { res = 0.0f; }
        v_elseif(inp < 1.0f) { res = std::numeric_limits<float>::quiet_NaN(); }
        v_endif

        if constexpr (!is_fp32_dest_acc_en) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = res;
        sfpi::dst_reg++;
    }
}

/** @brief Dest acosh op type: its own row loop, not unrolled because the row is long. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<AcoshMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<AcoshMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { AcoshMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = AcoshMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

// Whether BF16 DEST runs the generated asinh kernel as one call over the whole tile.
inline constexpr bool asinh_bf16_whole_tile = false;

// asinh(x) = sign(x) * log(|x| + sqrt(x^2 + 1)), reformulated to remove the
// cancellation at x -> 0 and the x^2 overflow at large |x|. Regions in a = |x|:
//   a < 0.75          -> a * P(a^2), degree-6 minimax polynomial (<=1 ulp)
//   0.75 <= a < 2^28  -> log1p(a + a*a / (1 + sqrt(1 + a*a)))  (cancellation-free)
//   a >= 2^28         -> ln(2a) = LN2 + log1p(a - 1)           (avoids x^2 overflow)
// Sign is restored at the end. The small region is a plain polynomial (no
// sqrt/reciprocal/log1p), which keeps SFPU register pressure within the reload
// budget. The mid region uses a + sqrt(1+a^2) - 1 = a + a^2 / (1 + sqrt(1+a^2))
// so the log1p argument never loses precision through a subtract-1 cancellation;
// the large region exits the x^2 regime entirely so |x| up to fp32 max no longer
// overflows (the old x^2 + 1 produced +inf at ~1.84e19).
/** @brief Asinh math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct AsinhMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        // log1p owns the program registers.
        log1p_init<false /*APPROXIMATION_MODE*/, false /*FAST_APPROX*/, IS_FP32>();
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat inp) {
        constexpr float LOG1P_LARGE = 268435456.0f;  // 2^28
        constexpr float LN2 = 0.6931471805599453f;

        // |x| is held up to log1p and recomputed after it, and x*x is recomputed at each use.
        // log1p uses seven of the eight LRegs, so only inp can stay live across it.
        // Build the log1p argument over |x|, run the shared log1p, then overwrite the
        // |x| < 0.75 lanes with the direct polynomial. Sign is restored from inp.
        sfpi::vFloat a = sfpi::abs(inp);

        // Mid/large region (|x| >= 0.75): asinh(|x|) = log1p(arg). The large
        // sub-region drops the x^2 term (LN2 + log1p(|x| - 1)) to dodge fp32
        // overflow. For the safe sub-region use the cancellation-free identity
        //   |x| + sqrt(1+x^2) - 1 = |x| + x^2 / (1 + sqrt(1+x^2))
        // which avoids the subtract-1 cancellation that otherwise costs ~3-4 ulp
        // near the crossover. Lanes below 0.75 also take the mid formula, which stays
        // finite there, and are overwritten by the polynomial after log1p.
        sfpi::vFloat arg = a - 1.0f;
        v_if(a < LOG1P_LARGE) {
            sfpi::vFloat root = _sfpu_sqrt_ge0_<IS_FP32>(inp * inp + 1.0f);
            arg = a + (inp * inp) * _sfpu_reciprocal_gt0_<IS_FP32>(1.0f + root);
        }
        v_endif;

        // [FIX] Pass arg directly to log1p (see acosh): the Quasar mid-kernel Dest
        // store->reload returns the stale pre-store value.
        sfpi::vFloat res = calculate_log1p_fp32<IS_FP32>(arg);
        // Recompute |x| rather than hold it across log1p, which leaves no LReg free.
        a = sfpi::abs(inp);
        v_if(a >= LOG1P_LARGE) { res = res + LN2; }
        v_endif;

        // Small region (|x| < 0.75): asinh(|x|) = |x| * P(x^2), a degree-6 (in x^2)
        // minimax fit (<=1 ulp on [0, 0.75]). No sqrt/reciprocal/log1p here.
        v_if(a < 0.75f) {
            sfpi::vFloat s = inp * inp;
            sfpi::vFloat p = 4.375355784e-03f;
            p = p * s + -1.484858524e-02f;
            p = p * s + 2.785361186e-02f;
            p = p * s + -4.417778924e-02f;
            p = p * s + 7.495806366e-02f;
            p = p * s + -1.666652262e-01f;
            p = p * s + 1.000000000e+00f;
            res = a * p;
        }
        v_endif;

        // res is asinh(|x|) >= 0; restore the original sign.
        res = sfpi::copysgn(res, inp);

        if constexpr (!IS_FP32) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        return res;
    }
};

/** @brief Math of op::Asinh on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Asinh, LAYOUT> {
    using type = AsinhMath<LAYOUT == sfpi::DataLayout::F32>;
};

// asinh(x) = sign(x) * log(|x| + sqrt(x^2 + 1)), reformulated to remove the
// cancellation at x -> 0 and the x^2 overflow at large |x|. Regions in a = |x|:
//   a < 0.75          -> a * P(a^2), degree-6 minimax polynomial (<=1 ulp)
//   0.75 <= a < 2^28  -> log1p(a + a*a / (1 + sqrt(1 + a*a)))  (cancellation-free)
//   a >= 2^28         -> ln(2a) = LN2 + log1p(a - 1)           (avoids x^2 overflow)
// Sign is restored at the end. The small region is a plain polynomial (no
// sqrt/reciprocal/log1p), which keeps SFPU register pressure within the reload
// budget. The mid region uses a + sqrt(1+a^2) - 1 = a + a^2 / (1 + sqrt(1+a^2))
// so the log1p argument never loses precision through a subtract-1 cancellation;
// the large region exits the x^2 regime entirely so |x| up to fp32 max no longer
// overflows (the old x^2 + 1 produced +inf at ~1.84e19).
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_asinh() {
    constexpr float LOG1P_LARGE = 268435456.0f;  // 2^28
    constexpr float LN2 = 0.6931471805599453f;
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        // |x| is held up to log1p and recomputed after it, and x*x is recomputed at each use.
        // log1p uses seven of the eight LRegs, so only inp can stay live across it.
        // Build the log1p argument over |x|, run the shared log1p, then overwrite the
        // |x| < 0.75 lanes with the direct polynomial. Sign is restored from inp.
        sfpi::vFloat inp = sfpi::dst_reg[0];
        sfpi::vFloat a = sfpi::abs(inp);

        // Mid/large region (|x| >= 0.75): asinh(|x|) = log1p(arg). The large
        // sub-region drops the x^2 term (LN2 + log1p(|x| - 1)) to dodge fp32
        // overflow. For the safe sub-region use the cancellation-free identity
        //   |x| + sqrt(1+x^2) - 1 = |x| + x^2 / (1 + sqrt(1+x^2))
        // which avoids the subtract-1 cancellation that otherwise costs ~3-4 ulp
        // near the crossover. Lanes below 0.75 also take the mid formula, which stays
        // finite there, and are overwritten by the polynomial after log1p.
        sfpi::vFloat arg = a - 1.0f;
        v_if(a < LOG1P_LARGE) {
            sfpi::vFloat root = _sfpu_sqrt_ge0_<is_fp32_dest_acc_en>(inp * inp + 1.0f);
            arg = a + (inp * inp) * _sfpu_reciprocal_gt0_<is_fp32_dest_acc_en>(1.0f + root);
        }
        v_endif

        // [FIX] Pass arg directly to log1p (see acosh): the Quasar mid-kernel Dest
        // store->reload returns the stale pre-store value.
        sfpi::vFloat res = calculate_log1p_fp32<is_fp32_dest_acc_en>(arg);
        // Recompute |x| rather than hold it across log1p, which leaves no LReg free.
        a = sfpi::abs(inp);
        v_if(a >= LOG1P_LARGE) { res = res + LN2; }
        v_endif

        // Small region (|x| < 0.75): asinh(|x|) = |x| * P(x^2), a degree-6 (in x^2)
        // minimax fit (<=1 ulp on [0, 0.75]). No sqrt/reciprocal/log1p here.
        v_if(a < 0.75f) {
            sfpi::vFloat s = inp * inp;
            sfpi::vFloat p = 4.375355784e-03f;
            p = p * s + -1.484858524e-02f;
            p = p * s + 2.785361186e-02f;
            p = p * s + -4.417778924e-02f;
            p = p * s + 7.495806366e-02f;
            p = p * s + -1.666652262e-01f;
            p = p * s + 1.000000000e+00f;
            res = a * p;
        }
        v_endif

        // res is asinh(|x|) >= 0; restore the original sign.
        res = sfpi::copysgn(res, inp);

        if constexpr (!is_fp32_dest_acc_en) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = res;
        sfpi::dst_reg++;
    }
}

/** @brief Dest asinh op type: its own row loop, not unrolled because the row is long. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<AsinhMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<AsinhMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { AsinhMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = AsinhMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

// atanh(x) = 0.5 * log((1 + x) / (1 - x)), reformulated as
// 0.5 * log1p(2 * x / (1 - x)) to remove the cancellation at x -> 0 and the
// (1 + x)/(1 - x) ratio that loses precision there.
//   |x| > 1   -> NaN
//   |x| == 1  -> copysgn(+inf, x)
//   else      -> sign(x) * 0.5 * log1p(2 * a / (1 - a)),  a = |x|
// Working with a = |x| keeps 1 - a positive (away from 0 except at the |x| == 1
// boundary, handled separately), and the sign is restored at the end.
/** @brief Atanh math policy, shared by Dest and SrcS. */
template <bool IS_FP32>
struct AtanhMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        // log1p owns the program registers; the reciprocal used is self-contained.
        log1p_init<false /*APPROXIMATION_MODE*/, false /*FAST_APPROX*/, IS_FP32>();
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat inp) {
        sfpi::vFloat a = sfpi::abs(inp);

        // Clamp |x| >= 1 lanes to 0 so the interior formula stays finite there;
        // those lanes are overwritten by the boundary fix-up below.
        v_if(a >= 1.0f) { a = 0.0f; }
        v_endif;

        // Build the log1p argument. The boundary lanes are restored from `inp`
        // afterwards.
        sfpi::vFloat den = 1.0f - a;
        // [FIX] Pass arg directly to log1p (see acosh): the Quasar mid-kernel Dest
        // store->reload returns the stale pre-store value.
        sfpi::vFloat arg = (a + a) * _sfpu_reciprocal_gt0_<IS_FP32>(den);

        sfpi::vFloat res = calculate_log1p_fp32<IS_FP32>(arg);
        res = sfpi::copysgn(0.5f * res, inp);

        // Boundary fix-ups: |x| == 1 -> +/-inf, |x| > 1 -> NaN. abs(inp) is
        // recomputed inline here rather than cached in a register; a cached
        // |x| - 1 variant pushed the allocator past the reload budget.
        v_if(sfpi::abs(inp) > 1.0f) { res = std::numeric_limits<float>::quiet_NaN(); }
        v_elseif(sfpi::abs(inp) == 1.0f) {
            sfpi::vFloat inf = std::numeric_limits<float>::infinity();
            res = sfpi::copysgn(inf, inp);
        }
        v_endif;

        if constexpr (!IS_FP32) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        return res;
    }
};

/** @brief Math of op::Atanh on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Atanh, LAYOUT> {
    using type = AtanhMath<LAYOUT == sfpi::DataLayout::F32>;
};

// atanh(x) = 0.5 * log((1 + x) / (1 - x)), reformulated as
// 0.5 * log1p(2 * x / (1 - x)) to remove the cancellation at x -> 0 and the
// (1 + x)/(1 - x) ratio that loses precision there.
//   |x| > 1   -> NaN
//   |x| == 1  -> copysgn(+inf, x)
//   else      -> sign(x) * 0.5 * log1p(2 * a / (1 - a)),  a = |x|
// Working with a = |x| keeps 1 - a positive (away from 0 except at the |x| == 1
// boundary, handled separately), and the sign is restored at the end.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_atanh() {
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat inp = sfpi::dst_reg[0];
        sfpi::vFloat a = sfpi::abs(inp);

        // Clamp |x| >= 1 lanes to 0 so the interior formula stays finite there;
        // those lanes are overwritten by the boundary fix-up below.
        v_if(a >= 1.0f) { a = 0.0f; }
        v_endif

        // Build the log1p argument. The boundary lanes are restored from `inp`
        // afterwards.
        sfpi::vFloat den = 1.0f - a;
        // [FIX] Pass arg directly to log1p (see acosh): the Quasar mid-kernel Dest
        // store->reload returns the stale pre-store value.
        sfpi::vFloat arg = (a + a) * _sfpu_reciprocal_gt0_<is_fp32_dest_acc_en>(den);

        sfpi::vFloat res = calculate_log1p_fp32<is_fp32_dest_acc_en>(arg);
        res = sfpi::copysgn(0.5f * res, inp);

        // Boundary fix-ups: |x| == 1 -> +/-inf, |x| > 1 -> NaN. abs(inp) is
        // recomputed inline here rather than cached in a register; a cached
        // |x| - 1 variant pushed the allocator past the reload budget.
        v_if(sfpi::abs(inp) > 1.0f) { res = std::numeric_limits<float>::quiet_NaN(); }
        v_elseif(sfpi::abs(inp) == 1.0f) {
            sfpi::vFloat inf = std::numeric_limits<float>::infinity();
            res = sfpi::copysgn(inf, inp);
        }
        v_endif

        if constexpr (!is_fp32_dest_acc_en) {
            res = sfpi::convert<sfpi::vFloat16b>(res, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = res;
        sfpi::dst_reg++;
    }
}

/** @brief Dest atanh op type: its own row loop, not unrolled because the row is long. */
template <bool IS_FP32, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<AtanhMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<AtanhMath<IS_FP32>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { AtanhMath<IS_FP32>::init_op(); }
    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Math = AtanhMath<IS_FP32>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<Math>();
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void init_inverse_hyperbolic() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // asinh/acosh route through calculate_log1p_fp32, which expects the log1p
    // polynomial constants in vConstFloatPrgm0/1/2. The sqrt used internally is
    // self-contained (_sfpu_sqrt_ge0_) and does not touch the program registers.
    log1p_init<APPROXIMATION_MODE, false, is_fp32_dest_acc_en>();
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
void init_atanh() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // atanh routes through calculate_log1p_fp32; the reciprocal it uses is the
    // self-contained _sfpu_reciprocal_gt0_, so log1p owns the program registers.
    log1p_init<APPROXIMATION_MODE, false, is_fp32_dest_acc_en>();
}

// Single entry points for the trigonometry / inverse-hyperbolic family, matching
// the unary-SFPU harness contract (one init + one calculate, templated on the op).
// The if-constexpr switch selects the per-op body above; only the five ops in the
// harness is_trig_op set (sine/cosine/acosh/asinh/atanh) are valid.
template <SfpuType OPERATION, bool is_fp32_dest_acc_en>
inline void init_trigonometry() {
    static_assert(
        OPERATION == SfpuType::sine || OPERATION == SfpuType::cosine || OPERATION == SfpuType::acosh ||
            OPERATION == SfpuType::asinh || OPERATION == SfpuType::atanh,
        "init_trigonometry: OPERATION must be a trigonometry SfpuType (sine/cosine/acosh/asinh/atanh)");

    if constexpr (OPERATION == SfpuType::sine) {
        sine_init<false /* APPROXIMATION_MODE */>();
    } else if constexpr (OPERATION == SfpuType::cosine) {
        cosine_init<false /* APPROXIMATION_MODE */>();
    } else if constexpr (OPERATION == SfpuType::acosh || OPERATION == SfpuType::asinh) {
        init_inverse_hyperbolic<false /* APPROXIMATION_MODE */, is_fp32_dest_acc_en>();
    } else if constexpr (OPERATION == SfpuType::atanh) {
        init_atanh<false /* APPROXIMATION_MODE */, is_fp32_dest_acc_en>();
    }
}

template <SfpuType OPERATION, bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_trigonometry() {
    static_assert(
        OPERATION == SfpuType::sine || OPERATION == SfpuType::cosine || OPERATION == SfpuType::acosh ||
            OPERATION == SfpuType::asinh || OPERATION == SfpuType::atanh,
        "calculate_trigonometry: OPERATION must be a trigonometry SfpuType (sine/cosine/acosh/asinh/atanh)");
    static_assert(
        !APPROXIMATION_MODE || OPERATION == SfpuType::sine || OPERATION == SfpuType::cosine,
        "calculate_trigonometry: APPROXIMATION_MODE only affects sine/cosine; pass false for acosh/asinh/atanh");

    if constexpr (OPERATION == SfpuType::sine) {
        calculate_sine<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS>();
    } else if constexpr (OPERATION == SfpuType::cosine) {
        calculate_cosine<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS>();
    } else if constexpr (OPERATION == SfpuType::acosh) {
        calculate_acosh<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS>();
    } else if constexpr (OPERATION == SfpuType::asinh) {
        calculate_asinh<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS>();
    } else if constexpr (OPERATION == SfpuType::atanh) {
        calculate_atanh<APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS>();
    }
}

}  // namespace ckernel::sfpu
