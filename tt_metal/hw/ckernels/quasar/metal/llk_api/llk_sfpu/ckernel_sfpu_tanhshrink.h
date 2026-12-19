// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_tanh.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// Whether BF16 DEST runs the generated tanhshrink kernel as one call over the whole tile.
inline constexpr bool tanhshrink_bf16_whole_tile = false;

// tanhshrink(x) = x - tanh(x).
// For small |x|, tanh(x) ~= x, so the subtractive form x - tanh(x) suffers catastrophic
// cancellation in bf16 (both operands round to the same value -> result 0). Instead, for
// |x| <= 1 we evaluate tanhshrink directly via the factored odd polynomial x^3 * Q(x^2)
// (Q is a minimax fit of (x - tanh(x))/x^3 on [0,1]); this preserves the x^3 leading
// behaviour and has no cancellation. For |x| > 1 the cancellation is mild, so we return
// x - tanh(x): bf16 uses a degree-3 tanh polynomial, fp32 the sigmoid form
// tanh(|x|) = 2 / (1 + 2^(-2 log2(e) |x|)) - 1 with an accurate 2^g and Newton reciprocal.
//
// Instruction count: a float literal that is not exactly bf16 costs two SFPLOADI, so
//  - init_op() parks three coefficients per dtype in vConstFloatPrgm0..2 (free operands),
//  - the other bf16 coefficients and the fp32 c5, c6 are bf16-exact (one SFPLOADI each),
//  - bf16 keeps Q2, Q3 and P0 in its Setup, so they load once per call, not per row.

/** @brief Tanhshrink math policy, shared by Dest and SrcS; IS_FP32 false rounds the result to bfloat16. */
template <bool IS_FP32>
struct TanhshrinkMath {
    using value_type = sfpi::vFloat;

    // Q2, Q3 and P0 of the bf16 polynomials, kept in registers across the rows; unset for fp32.
    struct Setup {
        sfpi::vFloat bq2;
        sfpi::vFloat bq3;
        sfpi::vFloat bp0;
    };

    static void init_op() {
        if constexpr (IS_FP32) {
            // Q0..Q2 of the fp32 small-|x| polynomial.
            sfpi::vConstFloatPrgm0 = 3.333333134651184e-01f;
            sfpi::vConstFloatPrgm1 = -1.3333125412464142e-01f;
            sfpi::vConstFloatPrgm2 = 5.393417924642563e-02f;
        } else {
            // Q0, Q1 of the bf16 small-|x| polynomial and a1 of the large-|x| tanh polynomial.
            sfpi::vConstFloatPrgm0 = 3.333e-01f;
            sfpi::vConstFloatPrgm1 = -1.322e-01f;
            sfpi::vConstFloatPrgm2 = 1.058f;
        }
    }

    sfpi_inline static Setup setup() {
        if constexpr (IS_FP32) {
            return {};
        } else {
            return {4.78515625e-02f, -1.055908203125e-02f, 6.2255859375e-02f};
        }
    }

    sfpi_inline static sfpi::vFloat apply([[maybe_unused]] const Setup& setup, sfpi::vFloat x) {
        sfpi::vFloat ax = sfpi::setsgn(x, 0);  // |x|

        // --- small |x| path: tanhshrink(x) = x^3 * Q(x^2) ---
        // bf16 needs degree 3 in x^2; fp32 degree 6 (plain Horner: the even/odd split costs an extra op).
        // fp32: Q0..Q2 in vConstFloatPrgm0..2; bf16: Q0, Q1 in vConstFloatPrgm0..1.
        sfpi::vFloat u = x * x;
        sfpi::vFloat Q;
        if constexpr (IS_FP32) {
            Q = PolynomialEvaluator::eval<PolynomialEvaluator::NoSplit>(
                u,
                sfpi::vConstFloatPrgm0,
                sfpi::vConstFloatPrgm1,
                sfpi::vConstFloatPrgm2,
                -2.1656692028e-02f,
                8.2110390067e-03f,
                -2.50244140625e-03f,
                4.177093505859375e-04f);
        } else {
            Q = PolynomialEvaluator::eval(u, sfpi::vConstFloatPrgm0, sfpi::vConstFloatPrgm1, setup.bq2, setup.bq3);
        }
        sfpi::vFloat result = x * u * Q;  // default = small path

        // --- large |x| path: x - tanh(x) ---
        v_if(ax > sfpi::vFloat(1.0f)) {
            if constexpr (IS_FP32) {
                // Evaluate on |x| (tanhshrink is odd). Clamp |x| to 9 (tanh(9) rounds to 1.0 in fp32)
                // so the saturation tail and +/-inf stay exact and t is bounded to [-26, -2.88].
                sfpi::vFloat axc = sfpi::min(ax, 9.0f);
                // e^(-2|x|) = 2^t = 2^j * 2^g with j = round(t) and g = t - j in [-0.5, 0.5]
                // (exact reduction, no ln2 multiply).
                constexpr float kNeg2Log2e = -2.88539008178e+00f;
                sfpi::vFloat t = axc * kNeg2Log2e;
                const sfpi::vFloat c231 = 12582912.0f;  // 2^23 + 2^22
                sfpi::vFloat tmp = t + c231;
                sfpi::vFloat g = t - (tmp - c231);
                // Degree-5 minimax 2^g (relative error ~1e-7, weighted by <= 0.21 in the result).
                sfpi::vFloat r = PolynomialEvaluator::eval<PolynomialEvaluator::NoSplit>(
                    g,
                    1.0f,
                    6.9314700365e-01f,
                    2.4022237957e-01f,
                    5.5507119745e-02f,
                    9.6718287095e-03f,
                    1.3275146484375e-03f);
                // 2^j: setexp takes the exponent from bits [7:0], where tmp holds j; + 127 adds the bias.
                sfpi::vFloat scale = sfpi::setexp(1.0f, sfpi::as<sfpi::vInt>(tmp) + 127);
                sfpi::vFloat s = r * scale + 1.0f;  // 1 + e^(-2|x|), in [1, 1.14]
                // 1/s by two Newton steps from the LUT seed. s is finite and >= 1, so the
                // zero / infinity NaN guard of _sfpu_reciprocal_ is not needed.
                sfpi::vFloat y = sfpi::approx_recip(s);
                sfpi::vFloat nt = s * y - 2.0f;
                y = y * -nt - 0.0f;
                nt = s * y - 2.0f;
                y = y * -nt - 0.0f;
                sfpi::vFloat tanh_ax = 2.f * y - 1.0f;  // tanh(|x|)
                result = sfpi::copysgn(ax - tanh_ax, x);
            } else {
                // tanh(|x|) via a degree-3 minimax fit on [1,3.3] (a1 in vConstFloatPrgm2).
                // The poly crosses 1.0 monotonically near x~3.05 and stays >1 beyond, so the
                // clamp to 1.0 holds the saturation tail exactly (including +/-inf).
                sfpi::vFloat p = PolynomialEvaluator::eval(
                    ax, setup.bp0, sfpi::vConstFloatPrgm2, -4.12109375e-01f, 5.4443359375e-02f);
                p = sfpi::min(p, 1.0f);
                sfpi::vFloat tanhx = sfpi::copysgn(p, x);  // tanh(-x) = -tanh(x)
                result = x - tanhx;
            }
        }
        v_endif;

        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        return result;
    }
};

/** @brief Math of op::Tanhshrink on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Tanhshrink, LAYOUT> {
    using type = TanhshrinkMath<LAYOUT == sfpi::DataLayout::F32>;
};

// tanhshrink(x) = x - tanh(x).
// For small |x|, tanh(x) ~= x, so the subtractive form x - tanh(x) suffers catastrophic
// cancellation in bf16 (both operands round to the same value -> result 0). Instead, for
// |x| <= 1 we evaluate tanhshrink directly via the factored odd polynomial x^3 * Q(x^2)
// (Q is a minimax fit of (x - tanh(x))/x^3 on [0,1]); this preserves the x^3 leading
// behaviour and has no cancellation. For |x| > 1 the cancellation is mild, so we return
// x - tanh(x): bf16 uses a degree-3 tanh polynomial, fp32 the sigmoid form
// tanh(|x|) = 2 / (1 + 2^(-2 log2(e) |x|)) - 1 with an accurate 2^g and Newton reciprocal.
//
// Instruction count: a float literal that is not exactly bf16 costs two SFPLOADI, so
//  - tanhshrink_init() parks three coefficients per dtype in vConstFloatPrgm0..2 (free operands),
//  - the other bf16 coefficients and the fp32 c5, c6 are bf16-exact (one SFPLOADI each),
//  - bf16 declares Q2, Q3 and P0 before the loop, so they load once per call, not per row.
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_tanhshrink() {
    const sfpi::vFloat bq2 = 4.78515625e-02f, bq3 = -1.055908203125e-02f, bp0 = 6.2255859375e-02f;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat ax = sfpi::setsgn(x, 0);  // |x|

        // --- small |x| path: tanhshrink(x) = x^3 * Q(x^2) ---
        // bf16 needs degree 3 in x^2; fp32 degree 6 (plain Horner: the even/odd split costs an extra op).
        // fp32: Q0..Q2 in vConstFloatPrgm0..2; bf16: Q0, Q1 in vConstFloatPrgm0..1.
        sfpi::vFloat u = x * x;
        sfpi::vFloat Q;
        if constexpr (is_fp32_dest_acc_en) {
            Q = PolynomialEvaluator::eval<PolynomialEvaluator::NoSplit>(
                u,
                sfpi::vConstFloatPrgm0,
                sfpi::vConstFloatPrgm1,
                sfpi::vConstFloatPrgm2,
                -2.1656692028e-02f,
                8.2110390067e-03f,
                -2.50244140625e-03f,
                4.177093505859375e-04f);
        } else {
            Q = PolynomialEvaluator::eval(u, sfpi::vConstFloatPrgm0, sfpi::vConstFloatPrgm1, bq2, bq3);
        }
        sfpi::vFloat result = x * u * Q;  // default = small path

        // --- large |x| path: x - tanh(x) ---
        v_if(ax > sfpi::vFloat(1.0f)) {
            if constexpr (is_fp32_dest_acc_en) {
                // Evaluate on |x| (tanhshrink is odd). Clamp |x| to 9 (tanh(9) rounds to 1.0 in fp32)
                // so the saturation tail and +/-inf stay exact and t is bounded to [-26, -2.88].
                sfpi::vFloat axc = sfpi::min(ax, 9.0f);
                // e^(-2|x|) = 2^t = 2^j * 2^g with j = round(t) and g = t - j in [-0.5, 0.5]
                // (exact reduction, no ln2 multiply).
                constexpr float kNeg2Log2e = -2.88539008178e+00f;
                sfpi::vFloat t = axc * kNeg2Log2e;
                const sfpi::vFloat c231 = 12582912.0f;  // 2^23 + 2^22
                sfpi::vFloat tmp = t + c231;
                sfpi::vFloat g = t - (tmp - c231);
                // Degree-5 minimax 2^g (relative error ~1e-7, weighted by <= 0.21 in the result).
                sfpi::vFloat r = PolynomialEvaluator::eval<PolynomialEvaluator::NoSplit>(
                    g,
                    1.0f,
                    6.9314700365e-01f,
                    2.4022237957e-01f,
                    5.5507119745e-02f,
                    9.6718287095e-03f,
                    1.3275146484375e-03f);
                // 2^j: setexp takes the exponent from bits [7:0], where tmp holds j; + 127 adds the bias.
                sfpi::vFloat scale = sfpi::setexp(1.0f, sfpi::as<sfpi::vInt>(tmp) + 127);
                sfpi::vFloat s = r * scale + 1.0f;  // 1 + e^(-2|x|), in [1, 1.14]
                // 1/s by two Newton steps from the LUT seed. s is finite and >= 1, so the
                // zero / infinity NaN guard of _sfpu_reciprocal_ is not needed.
                sfpi::vFloat y = sfpi::approx_recip(s);
                sfpi::vFloat nt = s * y - 2.0f;
                y = y * -nt - 0.0f;
                nt = s * y - 2.0f;
                y = y * -nt - 0.0f;
                sfpi::vFloat tanh_ax = 2.f * y - 1.0f;  // tanh(|x|)
                result = sfpi::copysgn(ax - tanh_ax, x);
            } else {
                // tanh(|x|) via a degree-3 minimax fit on [1,3.3] (a1 in vConstFloatPrgm2).
                // The poly crosses 1.0 monotonically near x~3.05 and stays >1 beyond, so the
                // clamp to 1.0 holds the saturation tail exactly (including +/-inf).
                sfpi::vFloat p =
                    PolynomialEvaluator::eval(ax, bp0, sfpi::vConstFloatPrgm2, -4.12109375e-01f, 5.4443359375e-02f);
                p = sfpi::min(p, 1.0f);
                sfpi::vFloat tanhx = sfpi::copysgn(p, x);  // tanh(-x) = -tanh(x)
                result = x - tanhx;
            }
        }
        v_endif;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void tanhshrink_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    if constexpr (is_fp32_dest_acc_en) {
        // Q0..Q2 of the fp32 small-|x| polynomial.
        sfpi::vConstFloatPrgm0 = 3.333333134651184e-01f;
        sfpi::vConstFloatPrgm1 = -1.3333125412464142e-01f;
        sfpi::vConstFloatPrgm2 = 5.393417924642563e-02f;
    } else {
        // Q0, Q1 of the bf16 small-|x| polynomial and a1 of the large-|x| tanh polynomial.
        sfpi::vConstFloatPrgm0 = 3.333e-01f;
        sfpi::vConstFloatPrgm1 = -1.322e-01f;
        sfpi::vConstFloatPrgm2 = 1.058f;
    }
}

}  // namespace ckernel::sfpu
